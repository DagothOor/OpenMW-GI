"""Build a ray-traceable scene for one interior cell.

Everything is expressed in Morrowind world units (1 unit ~ 1.4 cm).
The output is a flat triangle soup with per-vertex UV and colour, a
material table, a small texture atlas and a list of point lights.

Conventions copied from OpenMW 0.51 (see comments next to each rule):
  * reference rotation: R = (Rz(z) Ry(y) Rx(x))^T   (components/misc/convert.hpp)
  * NIF node transform: parent = M @ child with M = [R*s | t]
  * properties are inherited down the node tree, children override
  * vertex colours replace the material diffuse/ambient colour unless a
    NiVertexColorProperty says otherwise (components/nifosg/nifloader.cpp)
  * a light is placed at the node named "AttachLight" if present
    (components/sceneutil/lightutil.cpp)
"""
import io
import os
import sys
import tempfile

import math

import numpy as np

import flames
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "es3lib"))
from es3 import nif  # noqa: E402  (GPL-3 NIF reader by Greatness7, io_scene_mw)

TEX_RES = 32          # every texture is reduced to TEX_RES x TEX_RES for GI
KEEP_TYPES = {"Static", "Activator", "Container", "Door", "Light"}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ref_matrix(ref):
    """4x4 world matrix of a cell reference."""
    x, y, z = ref.get("rotation", [0, 0, 0])
    r = (rot_z(z) @ rot_y(y) @ rot_x(x)).T
    s = ref.get("scale", 1.0) or 1.0
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = ref.get("translation", [0, 0, 0])
    return m


def srgb_to_linear(c):
    """Engine colours are treated as gamma 2.2 encoded (see the GI notes)."""
    return np.power(np.clip(c, 0.0, None), 2.2)


# --------------------------------------------------------------------------
# texture cache: every texture becomes a TEX_RES^2 RGBA float block (sRGB)
# --------------------------------------------------------------------------
# Material maps for the diffuse reflectance of the bake, read the way the
# InteriorGI core shaders read them (lighting_pbr.glsl, specMapToPBR):
#   "off"   - none
#   "orm"   - <name>_orm: R occlusion, G roughness, B metalness.  Metal has no
#             diffuse reflection: albedo * (1 - metal).
#   "gloss" - <name>_spec in the OpenMW format: RGB = specular reflectance F0,
#             alpha = glossiness.  The light reflected as highlight is not
#             reflected diffusely: albedo * (1 - F), F = F0 + (1 - F0) / 21
#             (Schlick's Fresnel averaged over the hemisphere).
# The occlusion channel is not used: the bake computes the occlusion itself.
MATERIAL_MODE = "off"
MATERIAL_SUFFIX = {"orm": "_orm", "gloss": "_spec"}


def material_factor(img, mode):
    """Per texel factor on the LINEAR diffuse albedo from a material map
    (RGBA 0..1, already TEX_RES^2)."""
    if mode == "orm":
        return 1.0 - np.clip(img[..., 2], 0.0, 1.0)
    if mode == "gloss":
        # OpenMW _spec: reflectance of vanilla's highlight, 8 ks / (n + 2),
        # n = alpha * 255 (as lighting_pbr.glsl, specMapToPBR)
        n = np.clip(img[..., 3], 0.0, 1.0) * 255.0
        f0 = np.clip(img[..., :3].mean(-1) * 8.0 / (n + 2.0), 0.0, 1.0)
        return 1.0 - (f0 + (1.0 - f0) / 21.0)
    return np.ones(img.shape[:2], np.float32)


class TextureAtlas:
    def __init__(self, vfs):
        self.vfs = vfs
        self.index = {}
        self.blocks = []
        self.means = [1.0]           # mean linear luminance per slot, before material maps
        self.missing = set()
        self.true_albedo = set()     # slots loaded from --albedo-dir
        self.with_material = 0       # slots that got a material map
        # slot 0 is plain white (used when a shape has no texture)
        self.blocks.append(np.ones((TEX_RES, TEX_RES, 4), np.float32))

    def _material(self, name, block):
        mode = MATERIAL_MODE
        if mode not in MATERIAL_SUFFIX:
            return block
        base, _ext = os.path.splitext(name)
        path = self.vfs.texture(base + MATERIAL_SUFFIX[mode] + ".dds")
        if path is None or path.startswith("albedo:"):
            return block
        try:
            img = Image.open(io.BytesIO(self.vfs.read(path))).convert("RGBA")
            img = np.asarray(img.resize((TEX_RES, TEX_RES), Image.BOX), np.float32) / 255.0
        except Exception as e:  # noqa: BLE001
            print(f"  material map {path}: {e}")
            return block
        k = material_factor(img, mode)
        block = block.copy()
        block[..., :3] *= (k ** (1.0 / 2.2))[..., None]   # block is sRGB, k acts on linear
        self.with_material += 1
        return block

    def get(self, name):
        if not name:
            return 0
        key = name.lower()
        if key in self.index:
            return self.index[key]
        path = self.vfs.texture(name)
        idx = 0
        if path is None:
            self.missing.add(name)
        else:
            try:
                img = Image.open(io.BytesIO(self.vfs.read(path)))
                img = img.convert("RGBA")
                # box filter keeps the mean colour of the texture
                img = img.resize((TEX_RES, TEX_RES), Image.BOX)
                block = np.asarray(img, np.float32) / 255.0
                import prep
                mean = prep.texture_mean(block)
                if not path.startswith("albedo:"):
                    block = self._material(name, block)
                self.blocks.append(block)
                self.means.append(mean)
                idx = len(self.blocks) - 1
                if path.startswith("albedo:"):
                    self.true_albedo.add(idx)
            except Exception as e:  # noqa: BLE001
                print(f"  texture {path}: {e}")
                self.missing.add(name)
        self.index[key] = idx
        return idx

    def array(self):
        return np.stack(self.blocks).astype(np.float32)


# --------------------------------------------------------------------------
# NIF loading
# --------------------------------------------------------------------------
class MeshCache:
    def __init__(self, vfs, atlas):
        self.vfs = vfs
        self.atlas = atlas
        self.cache = {}
        self.missing = set()

    def load(self, mesh_path):
        key = mesh_path.lower()
        if key in self.cache:
            return self.cache[key]
        result = None
        if self.vfs.exists(mesh_path):
            data = self.vfs.read(mesh_path)
            fd, tmp = tempfile.mkstemp(suffix=".nif")
            os.write(fd, data)
            os.close(fd)
            try:
                stream = nif.NiStream()
                stream.load(tmp)
                result = self._extract(stream)
            except Exception as e:  # noqa: BLE001
                print(f"  mesh {mesh_path}: {e}")
            finally:
                os.remove(tmp)
        else:
            self.missing.add(mesh_path)
        self.cache[key] = result
        return result

    def _extract(self, stream):
        """Return (shapes, attach_light_position) in mesh space."""
        shapes = []
        attach = None
        has_marker_flag = False
        self._emitters = []
        self._root = None
        for root in stream.roots:
            for ed in _extra_datas(root):
                if isinstance(ed, nif.NiStringExtraData) and ed.string_data.upper() == "MRK":
                    has_marker_flag = True
        _discard_root_transform(stream)
        for root in stream.roots:
            if not isinstance(root, nif.NiAVObject):
                continue
            self._root = root
            self._walk(root, np.eye(4), {}, shapes, has_marker_flag)
            node = stream.find_object_by_name("AttachLight")
            if node is not None and attach is None:
                try:
                    m = node.matrix_relative_to(root) if node is not root else np.eye(4)
                    m = root.matrix @ m if node is not root else root.matrix
                    attach = m[:3, 3].copy()
                except ValueError:
                    pass
        # OpenMW (CheckEmptyLightVisitor): a light whose model has no
        # geometry and no particle system is "empty"; empty lights still light
        # the scene but are not passed to post-processing shaders.
        empty = True
        for obj in stream.objects():
            if isinstance(obj, (nif.NiTriShape, nif.NiTriStrips, nif.NiParticles)) and obj.data is not None:
                if not _under_collision(obj, stream):
                    empty = False
                    break
        return shapes, attach, empty, self._emitters, _source_radius(shapes, self._emitters)

    def _walk(self, obj, parent_m, props, shapes, markers):
        if obj is None:
            return
        name = (obj.name or "").lower()
        if isinstance(obj, nif.RootCollisionNode):
            return
        if obj.app_culled:  # hidden node (OpenMW skips its meshes)
            return
        if name.startswith(("shadow", "tri shadow")):
            return
        if markers and name.startswith("tri editormarker"):
            return
        if isinstance(obj, nif.NiBSParticleNode):
            # not solid geometry; additive particles glow -> light emitter
            try:
                self._particles(obj, parent_m @ obj.matrix, props)
            except Exception as e:  # noqa: BLE001
                print(f"  particles {obj.name}: {e}")
            return
        if isinstance(obj, nif.NiBillboardNode):
            return  # camera-facing sprites: not solid geometry
        m = parent_m @ obj.matrix
        props = dict(props)
        for p in obj.properties:
            if p is not None:
                props[type(p).__name__] = p
        if isinstance(obj, (nif.NiTriShape, nif.NiTriStrips)) and obj.data is not None:
            shape = self._shape(obj, m, props)
            if shape is not None:
                shapes.append(shape)
        children = getattr(obj, "children", None) or []
        if isinstance(obj, nif.NiSwitchNode) and not isinstance(obj, nif.NiLODNode):
            idx = obj.active_index
            children = children[idx:idx + 1]
        elif isinstance(obj, nif.NiLODNode):
            children = children[:1]  # highest detail level
        for child in children:
            self._walk(child, m, props, shapes, markers)

    def _particles(self, node, m, props):
        """Additive particle systems (magic sparks, flames) are self-luminous.
        Each system becomes a small physical light (no engine light):
        intensity I = L * A / pi in display-linear units, L = radiance of a
        sprite as drawn (texture * colour * alpha, linearised),
        A = summed sprite area of the particles alive at once."""
        for child in getattr(node, "children", None) or []:
            if child is None or not isinstance(child, nif.NiParticles):
                continue
            ctrl = child.controller
            n = 0
            while ctrl is not None and not isinstance(ctrl, nif.NiParticleSystemController) and n < 16:
                ctrl = ctrl.next
                n += 1
            if ctrl is None:
                continue
            cp = dict(props)
            for p in list(node.properties) + list(child.properties):
                if p is not None:
                    cp[type(p).__name__] = p
            ap = cp.get("NiAlphaProperty")
            if ap is None or not ap.alpha_blending or getattr(ap.dst_blend_mode, "name", str(ap.dst_blend_mode)) != "ONE":
                continue
            tex = cp.get("NiTexturingProperty")
            base = getattr(tex, "base_texture", None) if tex else None
            tex_id = 0
            if base is not None and base.source is not None and getattr(base.source, "filename", ""):
                tex_id = self.atlas.get(base.source.filename)
            blk = self.atlas.blocks[tex_id]
            mat = cp.get("NiMaterialProperty")
            diffuse = np.array(mat.diffuse_color if mat else (1, 1, 1), np.float64)
            malpha = float(mat.alpha) if mat else 1.0
            c0 = np.array(ctrl.initial_color, np.float64)
            # drawn colour per pixel, averaged over the sprite (src = alpha)
            rgba = blk.reshape(-1, 4).astype(np.float64)
            drawn = rgba[:, :3] * rgba[:, 3:4] * malpha * c0[3]
            drawn = drawn * diffuse * c0[:3]
            L = np.mean(np.clip(drawn, 0, 1) ** 2.2, 0)
            if ctrl.use_birth_rate:
                alive = min(ctrl.birth_rate * max(ctrl.lifespan, 0.0), float(len(getattr(ctrl, "particles", None) or []) or 1e9))
            else:
                alive = float(getattr(child.data, "num_particles", 0) or len(getattr(child.data, "vertices", []) or []))
            size = float(ctrl.initial_size)
            area = alive * (2.0 * size) ** 2 * 0.6  # grow/fade over the lifetime
            I = L * area / math.pi
            if I.max() <= 0:
                continue
            # emitter position; particles drift along the initial direction
            pos = m[:3, 3].copy()
            em = ctrl.emitter
            if em is not None and self._root is not None:
                try:
                    me = em.matrix_relative_to(self._root) if em is not self._root else np.eye(4)
                    pos = (self._root.matrix @ me)[:3, 3].copy()
                except ValueError:
                    pass
            nrm = np.array(ctrl.initial_normal, np.float64)
            if np.linalg.norm(nrm) > 0:
                nrm = nrm / np.linalg.norm(nrm)
            drift = min(abs(ctrl.speed) * max(ctrl.lifespan, 0.0) * 0.5, 128.0)
            # size of the glowing volume, as the radius of a sphere of the
            # same shadow softness.  A flame is a column: across, the emitter
            # box plus the glowing core of the sprite; along the flight
            # (2 * drift) the drift plus the core.  The core: in the vanilla
            # flame sprites (tx_firealpha01, tx_firealpha10) half the light
            # lies within 0.34..0.49 of the quad's half size, so 0.45 * size,
            # not the whole sprite.  Sphere radius = geometric mean of the
            # two half sizes.  (The whole sprite plus the drift gave a
            # candle 4.25 units = 6 cm and blurred every shadow of it.)
            ew = 0.5 * float(getattr(ctrl, "emitter_width", 0.0) or 0.0)
            eh = 0.5 * float(getattr(ctrl, "emitter_height", 0.0) or 0.0)
            ed = 0.5 * float(getattr(ctrl, "emitter_depth", 0.0) or 0.0)
            core = 0.45 * size
            across = math.sqrt(ew * ew + ed * ed) + core
            along = math.sqrt(eh * eh + drift * drift) + core
            shadow_r = math.sqrt(across * along)
            # extent (whole sprite plus path) stays as it was: flames.py
            # tells the kind and brightness of the fire by it
            extent = math.sqrt(ew * ew + eh * eh + ed * ed + drift * drift) + size
            self._emitters.append(dict(pos=pos + nrm * drift, inten=I, extent=extent, shadow_r=shadow_r))

    def _shape(self, obj, m, props):
        d = obj.data
        verts = np.asarray(d.vertices, np.float64)
        if len(verts) == 0:
            return None
        if isinstance(obj, nif.NiTriStrips):
            tris = []
            for strip in d.strips:
                for i in range(len(strip) - 2):
                    a, b, c = strip[i], strip[i + 1], strip[i + 2]
                    if a == b or b == c or a == c:
                        continue
                    tris.append((a, b, c) if i % 2 == 0 else (a, c, b))
            tris = np.array(tris, np.int64).reshape(-1, 3)
        else:
            tris = np.asarray(d.triangles, np.int64).reshape(-1, 3)
        if len(tris) == 0:
            return None
        n = len(verts)

        tex = props.get("NiTexturingProperty")
        base = getattr(tex, "base_texture", None) if tex else None
        glow = getattr(tex, "glow_texture", None) if tex else None
        uv_sets = np.asarray(d.uv_sets) if d.uv_sets is not None else np.zeros((0, 0, 2))
        uv_idx = base.uv_set if base is not None else 0
        if uv_sets.ndim == 3 and uv_sets.shape[0] > uv_idx and uv_sets.shape[1] == n:
            uv = uv_sets[uv_idx]
        elif uv_sets.ndim == 3 and uv_sets.shape[0] > 0 and uv_sets.shape[1] == n:
            uv = uv_sets[0]
        else:
            uv = np.zeros((n, 2))
        tex_id = 0
        if base is not None and base.source is not None and getattr(base.source, "filename", ""):
            tex_id = self.atlas.get(base.source.filename)
        glow_id = -1
        if glow is not None and glow.source is not None and getattr(glow.source, "filename", ""):
            glow_id = self.atlas.get(glow.source.filename)

        mat = props.get("NiMaterialProperty")
        diffuse = np.array(mat.diffuse_color if mat else (1, 1, 1), np.float64)
        emissive = np.array(mat.emissive_color if mat else (0, 0, 0), np.float64)
        alpha = float(mat.alpha) if mat else 1.0

        vc = np.asarray(d.vertex_colors, np.float64) if d.vertex_colors is not None else np.zeros((0, 4))
        has_vc = vc.ndim == 2 and len(vc) == n
        # OpenMW: vertex colours replace ambient+diffuse by default
        vc_mode = "ambdiff" if has_vc else "off"
        vcp = props.get("NiVertexColorProperty")
        if vcp is not None:
            if vcp.source_vertex_mode == 0:
                vc_mode = "off"
            elif vcp.source_vertex_mode == 1:
                vc_mode = "emissive"
            else:
                vc_mode = "ambdiff" if vcp.lighting_mode == 1 else "off"
        if not has_vc:
            vc_mode = "off"

        ap = props.get("NiAlphaProperty")
        blend = bool(ap and ap.alpha_blending)
        test = bool(ap and ap.alpha_testing)
        threshold = (ap.test_ref / 255.0) if ap is not None else 0.0
        sp = props.get("NiStencilProperty")
        # OpenMW: DrawMode::Both disables back-face culling
        two_sided = bool(sp is not None and int(sp.draw_mode) == 3)

        # per-vertex colour that multiplies the texture: albedo or emission
        col = np.ones((n, 4))
        col[:, :3] = diffuse
        col[:, 3] = alpha
        emis = np.tile(emissive, (n, 1))
        # reflectance for light bounces: material colour only; vertex colours
        # are baked occlusion/shading, which the tracer computes itself
        acol = np.tile(diffuse, (n, 1))
        if vc_mode == "ambdiff":
            col[:, :3] = vc[:, :3]
            col[:, 3] = vc[:, 3] * alpha
        elif vc_mode == "emissive":
            emis = vc[:, :3].copy()

        v4 = np.c_[verts, np.ones(n)]
        world = (m @ v4.T).T[:, :3]
        return dict(verts=world, tris=tris, uv=uv, col=col, emis=emis, acol=acol,
                    tex=tex_id, glow=glow_id, blend=blend, test=test,
                    threshold=threshold, two_sided=two_sided, name=obj.name)


def _source_radius(shapes, emitters):
    """Radius of the light emitting part of a lamp mesh (mesh units), for
    soft shadows: the flame particles if there are any, else the glowing
    (emissive / glow mapped) shapes, else the whole mesh."""
    if emitters:
        return max(e.get("shadow_r", e.get("extent", 0.0)) for e in emitters)
    pts = [s["verts"] for s in shapes if s["glow"] >= 0 or float(np.max(s["emis"])) > 0.0]
    if not pts:
        pts = [s["verts"] for s in shapes]
    if not pts:
        return 0.0
    v = np.concatenate(pts)
    c = 0.5 * (v.min(0) + v.max(0))
    return float(np.linalg.norm(v - c, axis=1).max())


def _discard_root_transform(stream):
    """OpenMW ignores the transform of the first record of a Morrowind NIF
    when it is a NiNode not named Bip01 (components/nif/node.cpp,
    NiNode::read: "Discard transformations for the root node").  Some
    vanilla meshes have a rotated root (In_impsmall_spiral_01: 90 degrees);
    keeping it puts their geometry where the game does not draw it."""
    objs = list(stream.objects())
    if not objs:
        return
    first = objs[0]
    if isinstance(first, nif.NiNode) and (first.name or "").lower() != "bip01":
        first.translation = np.zeros(3, np.float32)
        first.rotation = np.eye(3, dtype=np.float32)
        first.scale = 1.0


def _under_collision(target, stream):
    for root in stream.roots:
        if not isinstance(root, nif.NiAVObject):
            continue
        for node in root.descendants():
            if isinstance(node, nif.RootCollisionNode):
                for d in node.descendants():
                    if d is target:
                        return True
    return False


def _extra_datas(obj):
    ed = getattr(obj, "extra_data", None)
    seen = 0
    while ed is not None and seen < 64:
        yield ed
        ed = getattr(ed, "next", None) or getattr(ed, "extra_data", None)
        seen += 1


# --------------------------------------------------------------------------
# cell assembly
# --------------------------------------------------------------------------
def build_cell(cell, records, vfs, verbose=True, extra=None):
    """extra: optional function(atlas) -> list of shapes in world space (terrain)."""
    atlas = TextureAtlas(vfs)
    meshes = MeshCache(vfs, atlas)

    V, T, UV, COL, EMI, MAT, OWN, ACOL = [], [], [], [], [], [], [], []
    materials = []  # (tex, glow, blend, test, threshold, two_sided)
    mat_index = {}
    lights = []
    voff = 0
    skipped = {}

    for ref in cell.get("references", []):
        if ref.get("deleted"):
            continue
        base = records.get(ref["id"].lower())
        if base is None or base["type"] not in KEEP_TYPES:
            t = base["type"] if base else "missing"
            skipped[t] = skipped.get(t, 0) + 1
            continue
        rm = ref_matrix(ref)
        mesh = base.get("mesh") or ""
        loaded = meshes.load("meshes/" + mesh) if mesh else None
        shapes, attach, empty, emitters, src_r = loaded if loaded else ([], None, True, [], 0.0)
        sc_ = abs(np.linalg.det(rm[:3, :3])) ** (1.0 / 3.0)
        # a lamp's own flame is already its light; other glowing particle
        # systems (magic) become physical-only lights
        for e in (emitters if base["type"] != "Light" else []):
            lights.append(dict(id=base["id"] + "#particles", pos=(rm @ np.r_[e["pos"], 1.0])[:3],
                               color=np.zeros(3), radius=16.0, flicker=False, ftype=0,
                               negative=False, empty=True, phys_intensity=e["inten"] * sc_ * sc_))

        owner = -1
        if base["type"] == "Light":
            data = base.get("data", {})
            up = (data.get("flags", "") or "").upper()
            if "OFF_BY_DEFAULT" not in up:  # OpenMW does not create these lights
                pos = np.array(ref.get("translation", [0, 0, 0]), np.float64)
                if attach is not None:
                    pos = (rm @ np.r_[attach, 1.0])[:3]
                color = np.array(data.get("color", [0, 0, 0, 0])[:3], np.float64) / 255.0
                radius = max(float(data.get("radius", 0)), 16.0)  # OpenMW minimum
                flick = "FLICKER" in up or "PULSE" in up
                ftype = (2 if "FLICKER_SLOW" in up else 1 if "FLICKER" in up else
                         4 if "PULSE_SLOW" in up else 3 if "PULSE" in up else 0)
                owner = len(lights)
                L = dict(id=base["id"], pos=pos, color=color, radius=radius,
                         flicker=flick, ftype=ftype, negative="NEGATIVE" in up, empty=empty,
                         size=src_r * sc_)
                if flames.ENABLED and "NEGATIVE" not in up:
                    cd, kind = flames.flame_candela(mesh, up, emitters, sc_)
                    if cd is not None:
                        L["flame_int"] = flames.flame_colour(color) * cd * flames.CD_TO_UNITS
                        L["flame_kind"] = kind
                lights.append(L)

        for s in shapes:
            key = (s["tex"], s["glow"], s["blend"], s["test"], round(s["threshold"], 3),
                   s["two_sided"])
            if key not in mat_index:
                mat_index[key] = len(materials)
                materials.append(key)
            mid = mat_index[key]
            v4 = np.c_[s["verts"], np.ones(len(s["verts"]))]
            V.append((rm @ v4.T).T[:, :3])
            T.append(s["tris"] + voff)
            UV.append(s["uv"])
            COL.append(s["col"])
            EMI.append(s["emis"])
            ACOL.append(s["acol"])
            MAT.append(np.full(len(s["tris"]), mid, np.int32))
            OWN.append(np.full(len(s["tris"]), owner, np.int32))
            voff += len(s["verts"])

    for s in (extra(atlas) if extra else []):
        key = (s["tex"], s["glow"], s["blend"], s["test"], round(s["threshold"], 3), s["two_sided"])
        if key not in mat_index:
            mat_index[key] = len(materials)
            materials.append(key)
        V.append(s["verts"])
        T.append(s["tris"] + voff)
        UV.append(s["uv"])
        COL.append(s["col"])
        EMI.append(s["emis"])
        ACOL.append(s["acol"])
        MAT.append(np.full(len(s["tris"]), mat_index[key], np.int32))
        OWN.append(np.full(len(s["tris"]), -1, np.int32))
        voff += len(s["verts"])

    if V:
        verts = np.concatenate(V)
        tris = np.concatenate(T).astype(np.int32)
        uv = np.concatenate(UV)
        col = np.concatenate(COL)
        emi = np.concatenate(EMI)
        acol = np.concatenate(ACOL)
        tmat = np.concatenate(MAT)
        town = np.concatenate(OWN)
    else:
        verts = np.zeros((0, 3)); tris = np.zeros((0, 3), np.int32)
        uv = np.zeros((0, 2)); col = np.zeros((0, 4)); emi = np.zeros((0, 3)); acol = np.zeros((0, 3))
        tmat = np.zeros(0, np.int32); town = np.zeros(0, np.int32)

    if verbose:
        print(f"  {len(tris)} triangles, {len(lights)} lights, "
              f"{len(materials)} materials, {len(atlas.blocks)} textures")
        if meshes.missing:
            print(f"  missing meshes: {sorted(meshes.missing)[:10]}")
        if atlas.missing:
            print(f"  missing textures: {sorted(atlas.missing)[:10]}")
        if MATERIAL_MODE in MATERIAL_SUFFIX:
            print(f"  material maps ({MATERIAL_MODE}): {atlas.with_material} of {len(atlas.blocks) - 1} textures")
        if skipped:
            print(f"  skipped refs by type: {skipped}")

    return dict(verts=verts, tris=tris, uv=uv, col=col, emis=emi, acol=acol, tmat=tmat, town=town,
                materials=materials, atlas=atlas.array(), true_albedo=sorted(atlas.true_albedo), lights=lights,
                tex_names={v: k for k, v in atlas.index.items() if v > 0},
                tex_means=list(atlas.means),
                missing_meshes=sorted(meshes.missing),
                missing_textures=sorted(atlas.missing))


# --------------------------------------------------------------------------
# exteriors
# --------------------------------------------------------------------------
CELL_SIZE = 8192.0


def terrain_shapes(lands, grids, vfs_default="_land_default.dds"):
    """Terrain of the given cells as shapes, one per land texture. Each land
    vertex quad (128 units) takes the texture of its 16x16 texture square;
    textures repeat every 512 units like in the game (blending is ignored)."""
    def make(atlas):
        groups = {}
        for g in grids:
            land = lands.get(tuple(g))
            if land is None or land.get("heights") is None:
                continue
            h = land["heights"]
            vt = land["vtex"] if land.get("vtex") is not None else np.zeros((16, 16), np.int32)
            ox, oy = g[0] * CELL_SIZE, g[1] * CELL_SIZE
            for qy in range(64):
                for qx in range(64):
                    v = int(vt[qy // 4, qx // 4])
                    tex = vfs_default if v == 0 else land["ltex"].get(v - 1, vfs_default)
                    groups.setdefault(tex, []).append((ox, oy, qx, qy, h))
        shapes = []
        for tex, quads in groups.items():
            tid = atlas.get(tex)
            n = len(quads)
            verts = np.zeros((n * 4, 3))
            for i, (ox, oy, qx, qy, h) in enumerate(quads):
                for j, (dx, dy) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                    verts[i * 4 + j] = (ox + (qx + dx) * 128.0, oy + (qy + dy) * 128.0, h[qy + dy, qx + dx])
            base = np.arange(n)[:, None] * 4
            tris = np.concatenate([base + np.array([[0, 1, 2]]), base + np.array([[0, 2, 3]])]).astype(np.int64)
            uv = verts[:, :2] / 512.0
            shapes.append(dict(verts=verts, tris=tris, uv=uv, col=np.ones((n * 4, 4)),
                               emis=np.zeros((n * 4, 3)), acol=np.ones((n * 4, 3)),
                               tex=tid, glow=-1, blend=False, test=False, threshold=0.0,
                               two_sided=False))
        return shapes
    return make


def build_exterior(game, grids, ring=1, verbose=True):
    """Scene of a block of exterior cells: references and terrain of the cells
    plus `ring` cells around them (they cast shadows and reflect light)."""
    xs = [g[0] for g in grids]; ys = [g[1] for g in grids]
    allg = [(x, y) for x in range(min(xs) - ring, max(xs) + ring + 1)
            for y in range(min(ys) - ring, max(ys) + ring + 1)]
    refs = []
    for g in allg:
        c = game.exteriors.get(g)
        if c:
            refs.extend(c.get("references", []))
    cell = {"name": "exterior", "references": refs}
    sc = build_cell(cell, game.records, game.vfs, verbose, extra=terrain_shapes(game.lands, allg))
    sc["grids"] = list(grids)
    sc["all_grids"] = allg
    return sc
