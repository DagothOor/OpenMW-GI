"""Bakes ambient occlusion into the vertex colours of models (what was done by
hand in Blender), for whole folders at once.

What is computed for every vertex: the share of the light of an even sky
that reaches the vertex past the model itself, as the engine's ambient
light assumes (rays in all directions of the half space the vertex normal
points to, weighted by the cosine; up to --max-dist).  Light that the model
itself reflects back to the vertex is added (bounces), with the albedo of
the textures; alpha-tested surfaces (leaves) also let through light: a thin
leaf transmits about as much as it reflects.  Only the model itself is taken
into account: the ground and other objects are the job of the GI probes.

The result is written as vertex colour (sRGB, as the engine reads it),
times the artist's vertex paint.  The paint is taken from the original
model (--base: folder with the models before any AO was baked), else the
current vertex colours are kept and multiplied (--replace-paint: only their
tint is kept, for models whose vertex colours hold nothing but an old AO).

Usage:
  python aobake.py --cfg ".../openmw.cfg" --out ".../mods/AOBaked" --src ".../mods/Vurt's/ascadian"
  python aobake.py --cfg ... --out ... --vanilla "meshes/x/ex_hlaalu_stair*"
--src takes the meshes of a mod folder (repeatable); --vanilla takes game
paths with * wildcards, resolved like the game does (repeatable).
Vanilla models (taken from the .bsa archives or from --vanilla-dir folders)
first lose the shading painted into their vertex colours (the gradients
from vertex to vertex, a stand-in for light and shadow that the baked AO
replaces); the overall tone of each part and the colour tint stay.  Models of mods keep their vertex paint, it is
multiplied by the AO.
The copies keep their game path under --out; put --out in openmw.cfg after
the mods it was made from.
"""
import argparse
import fnmatch
import io
import os
import sys
import tempfile
import time

import numpy as np
from numba import njit, prange
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "es3lib"))

from es3 import nif  # noqa: E402
from game import find_in_data, parse_openmw_cfg  # noqa: E402
import tracer  # noqa: E402
from vcfix import neutral  # noqa: E402
from vfs import VFS, norm  # noqa: E402

TEX_RES = 128


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


# --------------------------------------------------------------------------
# model reading
# --------------------------------------------------------------------------
def collect_shapes(stream):
    """Visible triangle shapes with their transform to model space."""
    out = []

    def walk(obj, m, props):
        if obj is None or isinstance(obj, nif.RootCollisionNode) or obj.app_culled:
            return
        if isinstance(obj, (nif.NiBSParticleNode, nif.NiBillboardNode)):
            return
        name = (obj.name or "").lower()
        if name.startswith(("shadow", "tri shadow", "tri editormarker")):
            return
        m = m @ obj.matrix
        props = dict(props)
        for p in obj.properties:
            if p is not None:
                props[type(p).__name__] = p
        if isinstance(obj, (nif.NiTriShape, nif.NiTriStrips)) and obj.data is not None:
            out.append((obj, m, props))
        children = getattr(obj, "children", None) or []
        if isinstance(obj, nif.NiSwitchNode) and not isinstance(obj, nif.NiLODNode):
            children = children[obj.active_index:obj.active_index + 1]
        elif isinstance(obj, nif.NiLODNode):
            children = children[:1]
        for c in children:
            walk(c, m, props)

    for root in stream.roots:
        if isinstance(root, nif.NiAVObject):
            walk(root, np.eye(4), {})
    return out


def triangles(obj):
    d = obj.data
    if isinstance(obj, nif.NiTriStrips):
        tris = []
        for strip in d.strips:
            for i in range(len(strip) - 2):
                a, b, c = strip[i], strip[i + 1], strip[i + 2]
                if a == b or b == c or a == c:
                    continue
                tris.append((a, b, c) if i % 2 == 0 else (a, c, b))
        return np.array(tris, np.int64).reshape(-1, 3)
    return np.asarray(d.triangles, np.int64).reshape(-1, 3)


class Textures:
    """Small copies of the textures: alpha for the hit test, linear albedo."""

    def __init__(self, vfs):
        self.vfs = vfs
        self.ids = {}
        self.images = [np.ones((TEX_RES, TEX_RES, 4), np.float32)]  # 0 = white
        self.albedo = [1.0]

    def get(self, filename):
        if not filename:
            return 0
        key = norm(filename)
        if key in self.ids:
            return self.ids[key]
        tid = 0
        path = self.vfs.texture(filename)
        if path is not None:
            try:
                im = Image.open(io.BytesIO(self.vfs.read(path))).convert("RGBA").resize((TEX_RES, TEX_RES))
                a = np.asarray(im, np.float32) / 255.0
                lin = srgb_to_lin(a[:, :, :3])
                w = a[:, :, 3:4]
                alb = float((lin @ np.array([0.2126, 0.7152, 0.0722]) * w[:, :, 0]).sum() / max(w.sum(), 1e-6))
                self.images.append(a)
                self.albedo.append(alb)
                tid = len(self.images) - 1
            except Exception as e:  # noqa: BLE001
                print(f"    texture {filename}: {e}")
        self.ids[key] = tid
        return tid


# --------------------------------------------------------------------------
# ray casting
# --------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def cast(P, N, nrays, maxdist, verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
         bmin, bmax, ba, bb, order, town):
    """For every vertex and ray: hit triangle (-1 = open sky) and barycentrics."""
    nv = P.shape[0]
    htri = np.full((nv, nrays), -1, np.int32)
    hu = np.zeros((nv, nrays), np.float32)
    hv = np.zeros((nv, nrays), np.float32)
    for i in prange(nv):
        nx, ny, nz = N[i, 0], N[i, 1], N[i, 2]
        if abs(nz) < 0.9:
            ax, ay, az = 0.0, 0.0, 1.0
        else:
            ax, ay, az = 1.0, 0.0, 0.0
        t1x = ay * nz - az * ny
        t1y = az * nx - ax * nz
        t1z = ax * ny - ay * nx
        ln = np.sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
        t1x /= ln
        t1y /= ln
        t1z /= ln
        t2x = ny * t1z - nz * t1y
        t2y = nz * t1x - nx * t1z
        t2z = nx * t1y - ny * t1x
        rot = tracer.rand01(i, 7, 13)
        for k in range(nrays):
            # cosine weighted, stratified (Fibonacci spiral on the disc)
            u1 = (k + 0.5) / nrays
            ph = 6.2831853 * ((k * 0.6180339887 + rot) % 1.0)
            r = np.sqrt(u1)
            x = r * np.cos(ph)
            y = r * np.sin(ph)
            z = np.sqrt(max(0.0, 1.0 - u1))
            dx = x * t1x + y * t2x + z * nx
            dy = x * t1y + y * t2y + z * ny
            dz = x * t1z + y * t2z + z * nz
            ox = P[i, 0] + nx * 0.05
            oy = P[i, 1] + ny * 0.05
            oz = P[i, 2] + nz * 0.05
            t, tri, bu, bv = tracer.intersect(ox, oy, oz, dx, dy, dz, maxdist, False,
                                              verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                              bmin, bmax, ba, bb, order, i * 131 + k, town, -1)
            htri[i, k] = tri
            hu[i, k] = bu
            hv[i, k] = bv
    return htri, hu, hv


def load_base(path):
    """Shapes of an original model: name, model space vertices, paint."""
    stream = nif.NiStream()
    stream.load(path)
    out = []
    for obj, m, props in collect_shapes(stream):
        d = obj.data
        v = np.asarray(d.vertices, np.float64)
        if len(v) == 0:
            continue
        vw = v @ m[:3, :3].T + m[:3, 3]
        if d.vertex_colors is not None and len(d.vertex_colors) == len(v):
            paint = np.asarray(d.vertex_colors, np.float64)[:, :3]
        else:
            mat = props.get("NiMaterialProperty")
            paint = np.tile(np.array(mat.diffuse_color if mat else (1.0, 1.0, 1.0), np.float64), (len(v), 1))
        out.append(((obj.name or "").lower(), vw, paint))
    return out


def nearest(src, dst):
    """Index of the nearest point of src for every point of dst."""
    idx = np.empty(len(dst), np.int64)
    for a in range(0, len(dst), 2048):
        d = ((dst[a:a + 2048, None, :] - src[None, :, :]) ** 2).sum(2)
        idx[a:a + 2048] = d.argmin(1)
    return idx


def make_base_paint(base_shapes):
    """Paint for a shape of the processed model from the original: the shape
    with the same name (else all shapes), nearest vertex."""
    def get(s, _k):
        cand = [b for b in base_shapes if b[0] == s["name"]] or base_shapes
        if not cand:
            return None
        pv = np.concatenate([b[1] for b in cand])
        pc = np.concatenate([b[2] for b in cand])
        return pc[nearest(pv, s["v"])]
    return get


def bake_model(stream, tex, nrays, bounces, maxdist, leaf_t, base_paint=None, replace_paint=False):
    shapes = []
    for obj, m, props in collect_shapes(stream):
        if getattr(obj, "skin", None) is not None:
            continue  # animated (skinned) shapes: AO would be wrong when they move
        d = obj.data
        tr = triangles(obj)
        v = np.asarray(d.vertices, np.float64)
        if len(tr) == 0 or len(v) == 0:
            continue
        vw = v @ m[:3, :3].T + m[:3, 3]
        nrm = np.asarray(d.normals, np.float64) if d.normals is not None and len(d.normals) == len(v) else None
        if nrm is None:
            nrm = np.zeros_like(v)
            fn = np.cross(v[tr[:, 1]] - v[tr[:, 0]], v[tr[:, 2]] - v[tr[:, 0]])
            for j in range(3):
                np.add.at(nrm, tr[:, j], fn)
        nw = nrm @ m[:3, :3].T
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9)
        uvs = np.asarray(d.uv_sets) if d.uv_sets is not None and len(d.uv_sets) else None
        uv = uvs[0] if uvs is not None and uvs.ndim == 3 and uvs.shape[1] == len(v) else np.zeros((len(v), 2))
        tp = props.get("NiTexturingProperty")
        base = getattr(tp, "base_texture", None) if tp else None
        tid = tex.get(base.source.filename) if base is not None and base.source is not None else 0
        ap = props.get("NiAlphaProperty")
        flags = (1 if ap and ap.alpha_blending else 0) | (2 if ap and ap.alpha_testing else 0)
        thr = ap.test_ref / 255.0 if ap is not None else 0.0
        mat = props.get("NiMaterialProperty")
        mdiff = np.array(mat.diffuse_color if mat else (1.0, 1.0, 1.0), np.float64)
        malpha = float(mat.alpha) if mat else 1.0
        vcp = props.get("NiVertexColorProperty")
        vc = np.asarray(d.vertex_colors, np.float64) if d.vertex_colors is not None and len(d.vertex_colors) == len(v) else None
        if vcp is not None and vcp.source_vertex_mode != 2 and vc is not None:
            continue  # vertex colours used as glow or ignored: leave the shape alone
        shapes.append(dict(obj=obj, name=(obj.name or "").lower(), v=vw, n=nw, t=tr, uv=uv, tid=tid,
                           flags=flags, thr=thr, mdiff=mdiff, malpha=malpha, vc=vc))
    if not shapes:
        return False

    # one scene of all shapes
    off = 0
    V, T, UV, COL, TM = [], [], [], [], []
    mat_tex, mat_flags, mat_thr, mat_rho = [], [], [], []
    for k, s in enumerate(shapes):
        V.append(s["v"]); UV.append(s["uv"]); T.append(s["t"] + off)
        # alpha as the engine takes it: from the vertex colours if the shape
        # has them (they replace the material colour), else from the material
        a = s["vc"][:, 3] if s["vc"] is not None else np.full(len(s["v"]), s["malpha"])
        COL.append(np.column_stack([np.ones((len(s["v"]), 3)), a]))
        TM.append(np.full(len(s["t"]), k, np.int32))
        mat_tex.append(s["tid"]); mat_flags.append(s["flags"]); mat_thr.append(s["thr"])
        rho = tex.albedo[s["tid"]] * float(srgb_to_lin(s["mdiff"]).max())
        if s["flags"] & 2:
            rho *= 1.0 + leaf_t  # thin leaf: reflected + transmitted
        mat_rho.append(min(rho, 0.95))
        s["off"] = off
        off += len(s["v"])
    verts = np.concatenate(V).astype(np.float64)
    tris = np.concatenate(T).astype(np.int64)
    uv = np.concatenate(UV).astype(np.float64)
    col = np.concatenate(COL).astype(np.float64)
    tmat = np.concatenate(TM).astype(np.int32)
    atlas = np.stack(tex.images).astype(np.float32)
    bmin, bmax, ba, bb, order = tracer.build_bvh(verts, tris)
    town = np.zeros(len(tris), np.int32)
    normals = np.concatenate([s["n"] for s in shapes])
    htri, hu, hv = cast(verts, normals, nrays, maxdist, verts, tris, uv, col, tmat,
                        np.array(mat_tex, np.int32), np.array(mat_flags, np.int32), np.array(mat_thr, np.float64),
                        atlas, bmin, bmax, ba, bb, order, town)

    # sky visibility, then light reflected inside the model
    miss = htri < 0
    vis = miss.mean(1)
    E = vis.copy()
    rho_tri = np.array(mat_rho)[tmat]
    ht = np.where(miss, 0, htri)
    w0 = 1.0 - hu - hv
    for _ in range(bounces):
        Eh = w0 * E[tris[ht, 0]] + hu * E[tris[ht, 1]] + hv * E[tris[ht, 2]]
        E = vis + np.where(miss, 0.0, rho_tri[ht] * Eh).mean(1)
    E = np.clip(E, 0.0, 1.0)

    # write: the artist's paint times AO.  The paint is taken from the
    # original model given with --base (matched by shape name and nearest
    # vertex), else from the current vertex colours as they are
    # (or only their tint with --replace-paint, for models whose vertex
    # colours hold nothing but an old AO).
    for k, s in enumerate(shapes):
        ao = E[s["off"]:s["off"] + len(s["v"])]
        n = len(s["v"])
        paint = None
        if base_paint is not None:
            paint = base_paint(s, k)
        if paint is None:
            if s["vc"] is not None:
                rgb = s["vc"][:, :3]
                if replace_paint:
                    rgb = neutral(s["vc"])[:, :3]
                paint = rgb
            else:
                # vertex colours replace the material colour in the engine
                paint = np.tile(s["mdiff"], (n, 1))
        alpha = s["vc"][:, 3] if s["vc"] is not None else np.full(n, s["malpha"])
        out = np.empty((n, 4), np.float32)
        out[:, :3] = np.clip(paint * lin_to_srgb(ao)[:, None], 0.0, 1.0)
        out[:, 3] = alpha
        s["obj"].data.vertex_colors = out
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="openmw.cfg (to find textures)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", action="append", default=[], help="mod folder: all its meshes")
    ap.add_argument("--vanilla", action="append", default=[], help="game mesh path with wildcards")
    ap.add_argument("--rays", type=int, default=256)
    ap.add_argument("--bounces", type=int, default=3)
    ap.add_argument("--max-dist", type=float, default=64.0,
                    help="ray length in game units. Default 64 = half the probe spacing: farther occlusion "
                         "(a whole crown, a building) is in the GI probes, counting it here too would double it. "
                         "Without probes use a large value, e.g. 100000")
    ap.add_argument("--leaf-transmission", type=float, default=1.0,
                    help="light a leaf (alpha-tested surface) lets through, as share of what it reflects")
    ap.add_argument("--base", action="append", default=[],
                    help="folder with the original models (artist's vertex paint without AO), matched by file name")
    ap.add_argument("--replace-paint", action="store_true",
                    help="models without an original: drop the brightness of their vertex colours (they hold only an old AO)")
    ap.add_argument("--vanilla-dir", action="append", default=[],
                    help="data folder whose models are vanilla repacks (e.g. Morrowind Optimization Patch)")
    args = ap.parse_args()
    vanilla_dirs = [os.path.normcase(os.path.abspath(d)) for d in args.vanilla_dir]
    base_files = {}
    for bdir in args.base:
        for root, _dirs, files in os.walk(bdir):
            for fn in files:
                if fn.lower().endswith(".nif"):
                    base_files[fn.lower()] = os.path.join(root, fn)

    cfg = parse_openmw_cfg(args.cfg)
    data_dirs = [d for d in cfg["data"] if os.path.normcase(os.path.abspath(d)) != os.path.normcase(os.path.abspath(args.out))]
    bsas = [p for p in (find_in_data(b, data_dirs) for b in cfg["fallback-archive"]) if p]
    vfs = VFS(data_dirs, bsas)
    tex = Textures(vfs)

    jobs = []  # (game path, bytes)
    for src in args.src:
        for root, _dirs, files in os.walk(src):
            for fn in files:
                if fn.lower().endswith(".nif"):
                    full = os.path.join(root, fn)
                    if any(os.path.normcase(os.path.abspath(full)).startswith(os.path.normcase(os.path.abspath(b)) + os.sep)
                           for b in args.base):
                        continue  # the originals themselves
                    rel = norm(os.path.relpath(full, src))
                    with open(full, "rb") as f:
                        jobs.append((rel, f.read(), False))
    if args.vanilla:
        names = set(vfs.loose)
        for a in vfs.archives:
            names.update(a.files)
        for pat in args.vanilla:
            pat = norm(pat)
            for nm in sorted(names):
                if nm.endswith(".nif") and fnmatch.fnmatch(nm, pat):
                    kind, src = vfs.find(nm)
                    vanilla = kind == "bsa" or any(
                        os.path.normcase(os.path.abspath(src)).startswith(v + os.sep) for v in vanilla_dirs)
                    jobs.append((nm, vfs.read(nm), vanilla))
    print(f"{len(jobs)} models", flush=True)

    t0 = time.time()
    done = 0
    for k, (name, data, vanilla) in enumerate(jobs):
        fd, tmp = tempfile.mkstemp(suffix=".nif")
        os.write(fd, data)
        os.close(fd)
        try:
            stream = nif.NiStream()
            stream.load(tmp)
            bp = None
            bf = base_files.get(name.split("/")[-1])
            if bf is not None:
                bp = make_base_paint(load_base(bf))
            if bake_model(stream, tex, args.rays, args.bounces, args.max_dist, args.leaf_transmission,
                          bp, args.replace_paint or vanilla):
                dst = os.path.join(args.out, *name.split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                stream.save(dst)
                done += 1
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: {e}")
        finally:
            os.remove(tmp)
        print(f"  [{k + 1}/{len(jobs)}] {name} ({time.time() - t0:.0f}s)", flush=True)
    print(f"written {done} models to {args.out}")


if __name__ == "__main__":
    main()
