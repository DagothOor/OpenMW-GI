"""Validation renders from one camera:
  engine : what OpenMW draws with the InteriorGI core shaders (linear lighting)
  probes : what the post shader will produce (exact unshadowed direct * S
           from probes + indirect from probes)
  truth  : direct light with exact shadow rays + indirect from probes
           (shows the error of the probe shadow term alone)
"""
import math

import numpy as np
from numba import njit, prange
from PIL import Image

from tracer import intersect, tex_fetch
from baker import sample_grid, direct_light, vis_weight


@njit(cache=True)
def engine_light(px, py, pz, nx, ny, nz, lpos, lcol, lrad, lkc, lkl, lkq, ambient, out):
    for c in range(3):
        out[c] = ambient[c]
    for l in range(lpos.shape[0]):
        lx = lpos[l, 0] - px; ly = lpos[l, 1] - py; lz = lpos[l, 2] - pz
        d = math.sqrt(lx * lx + ly * ly + lz * lz)
        if d > 2.0 * lrad[l]:
            continue
        cs = (nx * lx + ny * ly + nz * lz) / d
        if cs <= 0.0:
            continue
        # InteriorGI core shaders (linear): I = d0^2 att(d0)^2.2, I / d^2, fade r..2r
        d0 = 0.5 * lrad[l]
        ill = d0 * d0 * (1.0 / (lkc[l] + lkl[l] * d0 + lkq[l] * d0 * d0)) ** 2.2 / max(d * d, 1.0)
        x = min(max(d / lrad[l] - 1.0, 0.0), 1.0)
        x = 1.0 - x * x
        x = 1.0 - x * x
        ill *= 1.0 - x
        for c in range(3):
            out[c] += lcol[l, c] * cs * ill


@njit(cache=True)
def shadow_factor(px, py, pz, nx, ny, nz, origin, spacing, dims, shadow, valid, vis):
    """S = D_sh(n)/D_un(n) interpolated like the shader does."""
    qx = px + nx * 0.3 * spacing - origin[0]
    qy = py + ny * 0.3 * spacing - origin[1]
    qz = pz + nz * 0.3 * spacing - origin[2]
    fx = qx / spacing; fy = qy / spacing; fz = qz / spacing
    ix = int(math.floor(fx)); iy = int(math.floor(fy)); iz = int(math.floor(fz))
    tx = fx - ix; ty = fy - iy; tz = fz - iz
    a = 0.0; b = 0.0; ws = 0.0
    for c in range(8):
        cx = ix + (c & 1); cy = iy + ((c >> 1) & 1); cz = iz + ((c >> 2) & 1)
        if cx < 0 or cy < 0 or cz < 0 or cx >= dims[0] or cy >= dims[1] or cz >= dims[2]:
            continue
        if valid[cx, cy, cz] == 0:
            continue
        w = (tx if c & 1 else 1.0 - tx) * (ty if (c >> 1) & 1 else 1.0 - ty) * (tz if (c >> 2) & 1 else 1.0 - tz)
        dx = origin[0] + cx * spacing - px; dy = origin[1] + cy * spacing - py; dz = origin[2] + cz * spacing - pz
        dl = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
        f = 0.5 * ((dx * nx + dy * ny + dz * nz) / dl + 1.0)
        w *= f * f + 0.02
        w *= vis_weight(vis, cx, cy, cz, qx - cx * spacing, qy - cy * spacing, qz - cz * spacing, spacing)
        s = shadow[cx, cy, cz, 0, 0] + shadow[cx, cy, cz, 0, 1] * nx + shadow[cx, cy, cz, 0, 2] * ny + shadow[cx, cy, cz, 0, 3] * nz
        u = shadow[cx, cy, cz, 1, 0] + shadow[cx, cy, cz, 1, 1] * nx + shadow[cx, cy, cz, 1, 2] * ny + shadow[cx, cy, cz, 1, 3] * nz
        a += w * max(s, 0.0); b += w * max(u, 0.0); ws += w
    if b <= 1e-8:
        return 1.0
    return min(max(a / b, 0.0), 1.0)


@njit(parallel=True, cache=True)
def _render(W, H, cam, fwd, right, up, fov,
            verts, tris, uv, col, emis, tmat, town, mat_tex, mat_glow, mat_flags, mat_thr, atlas,
            bmin, bmax, ba, bb, order,
            lpos, linten, lum, lcol_eng, lrad, lkc, lkl, lkq, ambient,
            origin, spacing, dims, eind, ebounce, shadow, valid, vis, lpp, lint_pp, lum_pp, leng):
    out = np.zeros((3, H, W, 3), np.float32)
    tanf = math.tan(fov * 0.5)
    for y in prange(H):
        e = np.zeros(3); d = np.zeros(3); du = np.zeros(3); le = np.zeros(3); eb = np.zeros(3); lx = np.zeros(3)
        for x in range(W):
            sx = (2.0 * (x + 0.5) / W - 1.0) * tanf * W / H
            sy = (1.0 - 2.0 * (y + 0.5) / H) * tanf
            dx = fwd[0] + sx * right[0] + sy * up[0]
            dy = fwd[1] + sx * right[1] + sy * up[1]
            dz = fwd[2] + sx * right[2] + sy * up[2]
            ln = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx /= ln; dy /= ln; dz /= ln
            t, tri, bu, bv = intersect(cam[0], cam[1], cam[2], dx, dy, dz, 1e7, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, y * W + x, town, -1)
            if tri < 0:
                continue
            i0, i1, i2 = tris[tri, 0], tris[tri, 1], tris[tri, 2]
            w = 1.0 - bu - bv
            px = cam[0] + dx * t; py = cam[1] + dy * t; pz = cam[2] + dz * t
            e1 = verts[i1] - verts[i0]; e2 = verts[i2] - verts[i0]
            nx = e1[1] * e2[2] - e1[2] * e2[1]; ny = e1[2] * e2[0] - e1[0] * e2[2]; nz = e1[0] * e2[1] - e1[1] * e2[0]
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-30
            nx /= nl; ny /= nl; nz /= nl
            if nx * dx + ny * dy + nz * dz > 0.0:
                nx = -nx; ny = -ny; nz = -nz
            u = w * uv[i0, 0] + bu * uv[i1, 0] + bv * uv[i2, 0]
            v = w * uv[i0, 1] + bu * uv[i1, 1] + bv * uv[i2, 1]
            m = tmat[tri]
            engine_light(px, py, pz, nx, ny, nz, lpos, lcol_eng, lrad, lkc, lkl, lkq, ambient, le)
            sample_grid(px, py, pz, nx, ny, nz, origin, spacing, dims, eind, valid, vis, e)
            sample_grid(px, py, pz, nx, ny, nz, origin, spacing, dims, ebounce, valid, vis, eb)
            # engine image: hidden lights come from engine_light (all lights) already
            # shader: unshadowed direct of shader-visible lights only
            direct_light(px, py, pz, nx, ny, nz, lpos, lint_pp, lum_pp, 0.0, False,
                         verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                         bmin, bmax, ba, bb, order, town, 0, du)
            direct_light(px, py, pz, nx, ny, nz, lpos, linten, lum, 0.0, True,
                         verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                         bmin, bmax, ba, bb, order, town, y * W + x, d)
            S = shadow_factor(px, py, pz, nx, ny, nz, origin, spacing, dims, shadow, valid, vis)
            for c in range(3):
                tx = tex_fetch(atlas, mat_tex[m], u, v, c) * (w * col[i0, c] + bu * col[i1, c] + bv * col[i2, c])
                em = (w * emis[i0, c] + bu * emis[i1, c] + bv * emis[i2, c])
                out[0, y, x, c] = tx * max(le[c], 0.0) ** (1.0 / 2.2) + tx * em
                ep = du[c] * S + e[c]
                out[1, y, x, c] = tx * ep ** (1.0 / 2.2) + tx * em
                et = d[c] + eb[c]
                out[2, y, x, c] = tx * et ** (1.0 / 2.2) + tx * em
    return out


def render(sc, res, cam, target, W=480, H=270, fov=math.radians(75), ambient=(0.35, 0.35, 0.35),
           att=None, flicker_now=1.0):
    from debug_view import look_at
    from baker import engine_attenuation
    f, r, u = look_at(cam, target)
    L = sc["lights"]
    lcol_eng = np.array([np.power(l["color"], 2.2) * (-1 if l["negative"] else 1) for l in L]).reshape(-1, 3)
    lrad = np.array([l["radius"] for l in L], np.float64)
    k = np.array([engine_attenuation(l["radius"], att) for l in L]).reshape(-1, 3)
    linten = sc["light_int"].copy()
    lum = linten @ np.array([0.2126, 0.7152, 0.0722])
    pp = sc["light_pp"].astype(np.float64)
    lint_pp = linten * pp[:, None]
    lum_pp = lum * pp
    img = _render(W, H, np.asarray(cam, np.float64), f, r, u, fov,
                  sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["emis"], sc["tmat"], sc["town"],
                  sc["mat_tex"], sc["mat_glow"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                  sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"],
                  sc["light_pos"], linten, lum, lcol_eng, lrad, k[:, 0].copy(), k[:, 1].copy(), k[:, 2].copy(),
                  np.power(np.asarray(ambient, np.float64), 2.2),
                  res["origin"], res["spacing"], np.asarray(res["dims"], np.int64), res["eind"], res["ebounce"],
                  res["shadow"], res["valid"], res["vis"], sc["light_pp"], lint_pp, lum_pp, res["leng"])
    return img


def save_triptych(img, path, labels=("engine", "probes", "exact shadows")):
    from PIL import ImageDraw
    rows = []
    for i in range(img.shape[0]):
        a = (np.clip(img[i], 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(a)
        ImageDraw.Draw(im).text((6, 4), labels[i], fill=(255, 255, 0))
        rows.append(np.asarray(im))
    Image.fromarray(np.concatenate(rows, 1)).save(path)
