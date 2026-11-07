"""BVH and ray casting with numba.

Only what the probe baker needs:
  * closest hit (with alpha-tested / alpha-blended surfaces)
  * shadow rays (any hit)
Alpha is taken from the reduced texture times the vertex/material alpha.
Alpha-tested surfaces block where alpha >= threshold (as the engine draws
them); alpha-blended surfaces block light in proportion to alpha, done
stochastically.
"""
import numpy as np
from numba import njit

LEAF_SIZE = 4


# --------------------------------------------------------------------------
# BVH build (binned SAH, python + numpy; fine for ~1e5 triangles)
# --------------------------------------------------------------------------
def build_bvh(verts, tris):
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    tmin = np.minimum(np.minimum(v0, v1), v2)
    tmax = np.maximum(np.maximum(v0, v1), v2)
    cent = (tmin + tmax) * 0.5
    n = len(tris)
    order = np.arange(n)
    nodes_min, nodes_max, nodes_a, nodes_b = [], [], [], []

    # iterative build: (index list, node slot)
    stack = [(order, 0)]
    nodes_min.append(None); nodes_max.append(None); nodes_a.append(0); nodes_b.append(0)
    out_order = []
    while stack:
        idx, slot = stack.pop()
        bmin = tmin[idx].min(0)
        bmax = tmax[idx].max(0)
        nodes_min[slot] = bmin
        nodes_max[slot] = bmax
        if len(idx) <= LEAF_SIZE:
            nodes_a[slot] = len(out_order)          # first triangle
            nodes_b[slot] = -len(idx)               # negative = leaf count
            out_order.extend(idx.tolist())
            continue
        c = cent[idx]
        cmin, cmax = c.min(0), c.max(0)
        ext = cmax - cmin
        axis = int(np.argmax(ext))
        if ext[axis] <= 1e-6:
            nodes_a[slot] = len(out_order)
            nodes_b[slot] = -len(idx)
            out_order.extend(idx.tolist())
            continue
        # binned SAH on the widest axis
        nb = 16
        b = np.clip(((c[:, axis] - cmin[axis]) / ext[axis] * nb).astype(int), 0, nb - 1)
        best_cost, best_split = np.inf, nb // 2
        cnt = np.bincount(b, minlength=nb)
        bmins = np.full((nb, 3), np.inf); bmaxs = np.full((nb, 3), -np.inf)
        for k in range(nb):
            sel = b == k
            if cnt[k]:
                bmins[k] = tmin[idx[sel]].min(0)
                bmaxs[k] = tmax[idx[sel]].max(0)

        def area(lo, hi):
            d = np.maximum(hi - lo, 0)
            return d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
        for s in range(1, nb):
            nl, nr = cnt[:s].sum(), cnt[s:].sum()
            if nl == 0 or nr == 0:
                continue
            al = area(bmins[:s].min(0), bmaxs[:s].max(0))
            ar = area(bmins[s:].min(0), bmaxs[s:].max(0))
            cost = al * nl + ar * nr
            if cost < best_cost:
                best_cost, best_split = cost, s
        left = idx[b < best_split]
        right = idx[b >= best_split]
        if len(left) == 0 or len(right) == 0:
            half = len(idx) // 2
            srt = idx[np.argsort(c[:, axis])]
            left, right = srt[:half], srt[half:]
        ls = len(nodes_min)
        for _ in range(2):
            nodes_min.append(None); nodes_max.append(None); nodes_a.append(0); nodes_b.append(0)
        nodes_a[slot] = ls          # left child, right = ls + 1
        nodes_b[slot] = 1           # positive = interior
        stack.append((right, ls + 1))
        stack.append((left, ls))
    bvh_min = np.array(nodes_min, np.float32)
    bvh_max = np.array(nodes_max, np.float32)
    bvh_a = np.array(nodes_a, np.int32)
    bvh_b = np.array(nodes_b, np.int32)
    tri_order = np.array(out_order, np.int32)
    return bvh_min, bvh_max, bvh_a, bvh_b, tri_order


# --------------------------------------------------------------------------
# random numbers (stateless hash, usable inside parallel loops)
# --------------------------------------------------------------------------
@njit(cache=True, inline="always")
def hash_u32(x):
    x = np.uint32(x)
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x7feb352d)
    x ^= x >> np.uint32(15)
    x *= np.uint32(0x846ca68b)
    x ^= x >> np.uint32(16)
    return x


@njit(cache=True, inline="always")
def rand01(a, b, c):
    h = hash_u32(np.uint32(a) * np.uint32(9781) + hash_u32(np.uint32(b) * np.uint32(6271) + hash_u32(c)))
    return (h & np.uint32(0xFFFFFF)) / 16777216.0


# --------------------------------------------------------------------------
# scene arrays used by the kernels
# --------------------------------------------------------------------------
@njit(cache=True, inline="always")
def tex_fetch(atlas, tex, u, v, ch):
    res = atlas.shape[1]
    fu = u - np.floor(u)
    fv = v - np.floor(v)
    x = int(fu * res)
    y = int(fv * res)
    if x >= res:
        x = res - 1
    if y >= res:
        y = res - 1
    return atlas[tex, y, x, ch]


@njit(cache=True)
def surface_alpha(t, bu, bv, tris, uv, col, tmat, mat_tex, atlas):
    i0, i1, i2 = tris[t, 0], tris[t, 1], tris[t, 2]
    w = 1.0 - bu - bv
    u = w * uv[i0, 0] + bu * uv[i1, 0] + bv * uv[i2, 0]
    v = w * uv[i0, 1] + bu * uv[i1, 1] + bv * uv[i2, 1]
    a = w * col[i0, 3] + bu * col[i1, 3] + bv * col[i2, 3]
    m = tmat[t]
    return a * tex_fetch(atlas, mat_tex[m], u, v, 3)


@njit(cache=True)
def accept_hit(t, bu, bv, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas, seed):
    """Alpha handling. flags bit0 = blend, bit1 = test."""
    m = tmat[t]
    f = mat_flags[m]
    if f & 3 == 0:
        return True
    a = surface_alpha(t, bu, bv, tris, uv, col, tmat, mat_tex, atlas)
    if f & 2:
        if a < mat_thr[m]:
            return False
        if not (f & 1):
            return True
    if f & 1:
        return rand01(seed, t, 77) < a
    return True


@njit(cache=True)
def intersect(ox, oy, oz, dx, dy, dz, tmax_in, any_hit,
              verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
              bmin, bmax, ba, bb, order, seed, town, ignore_owner):
    """Returns (t, tri, bu, bv). tri = -1 on miss.
    Triangles whose owner equals ignore_owner (>= 0) are transparent: a lamp's
    own shade does not shadow its own light (OpenMW lights cast no shadows,
    the Light record already stands for the light leaving the lamp)."""
    idx = 1.0 / dx if dx != 0.0 else 1e30
    idy = 1.0 / dy if dy != 0.0 else 1e30
    idz = 1.0 / dz if dz != 0.0 else 1e30
    best_t = tmax_in
    best_tri = -1
    best_u = 0.0
    best_v = 0.0
    stack = np.empty(64, np.int32)
    sp = 0
    stack[sp] = 0
    sp += 1
    while sp > 0:
        sp -= 1
        n = stack[sp]
        # slab test
        t1 = (bmin[n, 0] - ox) * idx
        t2 = (bmax[n, 0] - ox) * idx
        tn = min(t1, t2); tf = max(t1, t2)
        t1 = (bmin[n, 1] - oy) * idy
        t2 = (bmax[n, 1] - oy) * idy
        tn = max(tn, min(t1, t2)); tf = min(tf, max(t1, t2))
        t1 = (bmin[n, 2] - oz) * idz
        t2 = (bmax[n, 2] - oz) * idz
        tn = max(tn, min(t1, t2)); tf = min(tf, max(t1, t2))
        if tf < max(tn, 0.0) or tn > best_t:
            continue
        if bb[n] < 0:
            first = ba[n]
            for k in range(first, first - bb[n]):
                t = order[k]
                if ignore_owner >= 0 and town[t] == ignore_owner:
                    continue
                a0 = tris[t, 0]; a1 = tris[t, 1]; a2 = tris[t, 2]
                e1x = verts[a1, 0] - verts[a0, 0]
                e1y = verts[a1, 1] - verts[a0, 1]
                e1z = verts[a1, 2] - verts[a0, 2]
                e2x = verts[a2, 0] - verts[a0, 0]
                e2y = verts[a2, 1] - verts[a0, 1]
                e2z = verts[a2, 2] - verts[a0, 2]
                px = dy * e2z - dz * e2y
                py = dz * e2x - dx * e2z
                pz = dx * e2y - dy * e2x
                det = e1x * px + e1y * py + e1z * pz
                if abs(det) < 1e-12:
                    continue
                inv = 1.0 / det
                sx = ox - verts[a0, 0]
                sy = oy - verts[a0, 1]
                sz = oz - verts[a0, 2]
                u = (sx * px + sy * py + sz * pz) * inv
                if u < 0.0 or u > 1.0:
                    continue
                qx = sy * e1z - sz * e1y
                qy = sz * e1x - sx * e1z
                qz = sx * e1y - sy * e1x
                v = (dx * qx + dy * qy + dz * qz) * inv
                if v < 0.0 or u + v > 1.0:
                    continue
                tt = (e2x * qx + e2y * qy + e2z * qz) * inv
                if tt <= 1e-3 or tt >= best_t:
                    continue
                if not accept_hit(t, u, v, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas, seed):
                    continue
                best_t = tt
                best_tri = t
                best_u = u
                best_v = v
                if any_hit:
                    return best_t, best_tri, best_u, best_v
        else:
            if sp + 2 <= 64:
                stack[sp] = ba[n]
                stack[sp + 1] = ba[n] + 1
                sp += 2
    return best_t, best_tri, best_u, best_v


@njit(cache=True)
def intersect_front(ox, oy, oz, dx, dy, dz, tmax_in, any_hit,
              verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
              bmin, bmax, ba, bb, order, seed, town, ignore_owner):
    """As intersect, but one-sided triangles seen from behind are skipped,
    as the game draws them (back faces culled): a shell that the player
    sees through does not block light either.  Two-sided materials (flag 4)
    and alpha cards (flags 1, 2) still count from both sides.
    Returns (t, tri, bu, bv). tri = -1 on miss.
    Triangles whose owner equals ignore_owner (>= 0) are transparent: a lamp's
    own shade does not shadow its own light (OpenMW lights cast no shadows,
    the Light record already stands for the light leaving the lamp)."""
    idx = 1.0 / dx if dx != 0.0 else 1e30
    idy = 1.0 / dy if dy != 0.0 else 1e30
    idz = 1.0 / dz if dz != 0.0 else 1e30
    best_t = tmax_in
    best_tri = -1
    best_u = 0.0
    best_v = 0.0
    stack = np.empty(64, np.int32)
    sp = 0
    stack[sp] = 0
    sp += 1
    while sp > 0:
        sp -= 1
        n = stack[sp]
        # slab test
        t1 = (bmin[n, 0] - ox) * idx
        t2 = (bmax[n, 0] - ox) * idx
        tn = min(t1, t2); tf = max(t1, t2)
        t1 = (bmin[n, 1] - oy) * idy
        t2 = (bmax[n, 1] - oy) * idy
        tn = max(tn, min(t1, t2)); tf = min(tf, max(t1, t2))
        t1 = (bmin[n, 2] - oz) * idz
        t2 = (bmax[n, 2] - oz) * idz
        tn = max(tn, min(t1, t2)); tf = min(tf, max(t1, t2))
        if tf < max(tn, 0.0) or tn > best_t:
            continue
        if bb[n] < 0:
            first = ba[n]
            for k in range(first, first - bb[n]):
                t = order[k]
                if ignore_owner >= 0 and town[t] == ignore_owner:
                    continue
                a0 = tris[t, 0]; a1 = tris[t, 1]; a2 = tris[t, 2]
                e1x = verts[a1, 0] - verts[a0, 0]
                e1y = verts[a1, 1] - verts[a0, 1]
                e1z = verts[a1, 2] - verts[a0, 2]
                e2x = verts[a2, 0] - verts[a0, 0]
                e2y = verts[a2, 1] - verts[a0, 1]
                e2z = verts[a2, 2] - verts[a0, 2]
                px = dy * e2z - dz * e2y
                py = dz * e2x - dx * e2z
                pz = dx * e2y - dy * e2x
                det = e1x * px + e1y * py + e1z * pz
                if abs(det) < 1e-12:
                    continue
                if det < 0.0 and (mat_flags[tmat[t]] & 7) == 0:
                    continue   # back face of a one-sided surface
                inv = 1.0 / det
                sx = ox - verts[a0, 0]
                sy = oy - verts[a0, 1]
                sz = oz - verts[a0, 2]
                u = (sx * px + sy * py + sz * pz) * inv
                if u < 0.0 or u > 1.0:
                    continue
                qx = sy * e1z - sz * e1y
                qy = sz * e1x - sx * e1z
                qz = sx * e1y - sy * e1x
                v = (dx * qx + dy * qy + dz * qz) * inv
                if v < 0.0 or u + v > 1.0:
                    continue
                tt = (e2x * qx + e2y * qy + e2z * qz) * inv
                if tt <= 1e-3 or tt >= best_t:
                    continue
                if not accept_hit(t, u, v, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas, seed):
                    continue
                best_t = tt
                best_tri = t
                best_u = u
                best_v = v
                if any_hit:
                    return best_t, best_tri, best_u, best_v
        else:
            if sp + 2 <= 64:
                stack[sp] = ba[n]
                stack[sp + 1] = ba[n] + 1
                sp += 2
    return best_t, best_tri, best_u, best_v
