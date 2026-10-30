"""Debug renders: look at the assembled scene from a camera."""
import numpy as np
from numba import njit, prange
from PIL import Image

from tracer import intersect, tex_fetch


@njit(parallel=True, cache=True)
def _render(W, H, cam, fwd, right, up, fov, verts, tris, uv, col, emis, tmat,
            mat_tex, mat_flags, mat_thr, atlas, bmin, bmax, ba, bb, order, town):
    img = np.zeros((H, W, 3), np.float32)
    tanf = np.tan(fov * 0.5)
    for y in prange(H):
        for x in range(W):
            sx = (2.0 * (x + 0.5) / W - 1.0) * tanf * W / H
            sy = (1.0 - 2.0 * (y + 0.5) / H) * tanf
            dx = fwd[0] + sx * right[0] + sy * up[0]
            dy = fwd[1] + sx * right[1] + sy * up[1]
            dz = fwd[2] + sx * right[2] + sy * up[2]
            l = np.sqrt(dx * dx + dy * dy + dz * dz)
            dx /= l; dy /= l; dz /= l
            t, tri, bu, bv = intersect(cam[0], cam[1], cam[2], dx, dy, dz, 1e7, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr,
                                       atlas, bmin, bmax, ba, bb, order, y * W + x, town, -1)
            if tri < 0:
                continue
            i0, i1, i2 = tris[tri, 0], tris[tri, 1], tris[tri, 2]
            w = 1.0 - bu - bv
            u = w * uv[i0, 0] + bu * uv[i1, 0] + bv * uv[i2, 0]
            v = w * uv[i0, 1] + bu * uv[i1, 1] + bv * uv[i2, 1]
            e1 = verts[i1] - verts[i0]
            e2 = verts[i2] - verts[i0]
            nx = e1[1] * e2[2] - e1[2] * e2[1]
            ny = e1[2] * e2[0] - e1[0] * e2[2]
            nz = e1[0] * e2[1] - e1[1] * e2[0]
            nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-20
            cosv = abs(nx * dx + ny * dy + nz * dz) / nl
            back = (nx * dx + ny * dy + nz * dz) > 0
            m = tmat[tri]
            for c in range(3):
                a = tex_fetch(atlas, mat_tex[m], u, v, c) * (w * col[i0, c] + bu * col[i1, c] + bv * col[i2, c])
                img[y, x, c] = a * (0.35 + 0.65 * cosv)
            if back:
                img[y, x, 0] = 0.0
                img[y, x, 1] = 0.0
                img[y, x, 2] = 1.0
    return img


def look_at(cam, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - np.asarray(cam, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u


def render(sc, cam, target, path, W=640, H=360, fov=np.radians(75)):
    f, r, u = look_at(cam, target)
    img = _render(W, H, np.asarray(cam, np.float64), f, r, u, fov,
                  sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["emis"], sc["tmat"],
                  sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                  sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"], sc["town"])
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)
    return path
