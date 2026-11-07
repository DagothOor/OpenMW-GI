"""Terrain sun map: for every terrain vertex of the whole world the sun's
orbit at which the sun comes out from behind the terrain (rise) and the one
at which it goes behind the terrain (set).  Used by the exterior shaders for
sun shadows beyond the shadow map where there is no horizon map of our own
(mountains, hills far away).

Morrowind's sun runs along one fixed path (weather.cpp; horizon.sun_dir):
towards the sun ~ (400 o, -75, 400 - |400 o|), orbit o from -1 to 1.  For
K positions on that path (dense near both ends, where the sun is low and
shadows are long) the horizon angle of every vertex is found along the
sun's exact azimuth, over the whole world's terrain (no distance limit):

  the heights are sampled along parallel lines in the sun's azimuth, one
  line per vertex row/column; walking each line from the sun's side, the
  upper convex hull of the points passed so far gives each point the
  steepest slope towards the sun (the horizon) in amortized O(1).

The margin (sun elevation - horizon angle) is followed along the orbit; rise
= the orbit of the first change from shadow to sun (linear interpolation of
the margin between two positions), set = the last change from sun to
shadow.  A point that loses the sun in between and gets it back (a second
shadow interval) keeps only rise and set: the bake counts such points and
prints their share.  Water: the receiving points and the blockers at
max(height, 0) (the water surface).  Objects are not included.

Output (mod folder, textures/interiorgi):
  igi_terrain_sun.dds   R16F (half float), rise in the left half, set in the
                        right half (texel i = vertex i, row 0 = south), 8
                        texels gap between them, mipmaps (averaged)
  igi_terrain_sun.json  origin, spacing, size: read by the shader writer

python terrain_bake.py --cfg <openmw.cfg> --out <mod folder> [--spacing 128|256]
(data files and content list from openmw.cfg; 'match sunlight to sun' from
the settings.cfg next to it, as the exterior bake; the shaders are rebuilt
at the end).  Vanilla Morrowind: 64 sun positions in about 80 s.
"""
import argparse
import json
import math
import os
import struct
import time

import numpy as np
from numba import njit, prange

CELL = 8192.0
GAP = 8
MAX_TEX = 16384


def world_heights(lands):
    """All land heights on the 128-unit vertex grid, [ix, iy], water and holes
    at 0 (the sea surface).  Returns (H, origin (x, y))."""
    gx = [g[0] for g in lands]
    gy = [g[1] for g in lands]
    x0, x1, y0, y1 = min(gx), max(gx), min(gy), max(gy)
    nx = (x1 - x0 + 1) * 64 + 1
    ny = (y1 - y0 + 1) * 64 + 1
    H = np.zeros((nx, ny), np.float32)
    for (cx, cy), land in lands.items():
        h = land.get("heights")
        if h is None:
            continue
        ox = (cx - x0) * 64
        oy = (cy - y0) * 64
        H[ox:ox + 65, oy:oy + 65] = np.maximum(np.asarray(h, np.float32).T, 0.0)
    return H, (x0 * CELL, y0 * CELL)


NEAR = 16    # vertex steps traced along the exact ray (the rest from the lines)


@njit(cache=True)
def _line_far(prof, delay, out_h, out_d):
    """prof: heights along one line, its LAST sample on the sun's side.  For
    every sample i the point j >= i + delay with the steepest slope from i:
    out_h[i] its height, out_d[i] = j - i (0: none).  The line is walked from
    the sun's side; sample i + delay is added to the upper convex hull of the
    samples passed (stack, nearest on top), and the tangent from i is found
    by binary search on the hull (the slope from i along a convex hull rises
    and then falls)."""
    n = prof.shape[0]
    st = np.empty(n, np.int64)
    top = 0
    for i in range(n - 1, -1, -1):
        j = i + delay
        if j < n:
            hj = prof[j]
            while top >= 2:
                a = st[top - 1]
                b = st[top - 2]
                # a under the segment j-b: not on the hull
                if (prof[a] - hj) * (b - j) <= (prof[b] - hj) * (a - j):
                    top -= 1
                else:
                    break
            st[top] = j
            top += 1
        if top == 0:
            out_h[i] = prof[i]
            out_d[i] = 0.0
            continue
        hi = prof[i]
        lo = 0
        hi_ix = top - 1
        while lo < hi_ix:
            m = (lo + hi_ix) // 2
            # m: farther, m + 1: nearer; slope(m) >= slope(m + 1) -> max at m or before
            pa = st[m]
            pb = st[m + 1]
            if (prof[pa] - hi) * (pb - i) >= (prof[pb] - hi) * (pa - i):
                hi_ix = m
            else:
                lo = m + 1
        a = st[lo]
        out_h[i] = prof[a]
        out_d[i] = a - i


@njit(cache=True)
def _bil(H, x, y):
    nx, ny = H.shape
    if x < 0.0 or y < 0.0 or x > nx - 1.0 or y > ny - 1.0:
        return 0.0
    x0 = min(int(x), nx - 2)
    y0 = min(int(y), ny - 2)
    fx = x - x0
    fy = y - y0
    return ((1.0 - fx) * (1.0 - fy) * H[x0, y0] + fx * (1.0 - fy) * H[x0 + 1, y0]
            + (1.0 - fx) * fy * H[x0, y0 + 1] + fx * fy * H[x0 + 1, y0 + 1])


@njit(parallel=True, cache=True)
def horizon_dir(H, dx, dy, spacing):
    """Horizon slope of every vertex towards the horizontal direction (dx, dy)
    (unit, towards the sun).  Near (NEAR steps along the major axis): traced
    along the vertex's own ray, half a step apart.  Farther: lines along the
    major axis of (dx, dy), one per vertex row, walked from the sun's side
    (_line_far); a vertex between two lines takes their horizon points
    weighted by its position, seen from its own height (the lines are at
    most one vertex to the side, small against NEAR and more)."""
    nx, ny = H.shape
    swap = abs(dy) > abs(dx)
    if swap:
        A = H.T.copy()
        ax, ay = dy, dx
    else:
        A = H.copy()
        ax, ay = dx, dy
    na, nb = A.shape                   # walk along a (major), lines across b
    t = ay / ax                        # b change per a step
    step = spacing * math.sqrt(1.0 + t * t)
    sgn = 1 if ax > 0 else -1
    kmin = int(math.floor(min(0.0, -t * (na - 1)))) - 1
    kmax = nb + int(math.ceil(max(0.0, -t * (na - 1)))) + 1
    nk = kmax - kmin + 1
    LH = np.zeros((nk, na), np.float32)
    LD = np.zeros((nk, na), np.float32)
    for kk in prange(nk):
        k = kmin + kk
        prof = np.zeros(na, np.float64)
        for a in range(na):
            ia = a if sgn > 0 else na - 1 - a     # last sample towards the sun
            prof[ia] = _bil(A, float(a), k + t * a)
        oh = np.zeros(na, np.float64)
        od = np.zeros(na, np.float64)
        _line_far(prof, NEAR, oh, od)
        for a in range(na):
            ia = a if sgn > 0 else na - 1 - a
            LH[kk, a] = oh[ia]
            LD[kk, a] = od[ia]
    R = np.zeros((na, nb), np.float32)
    for a in prange(na):
        for b in range(nb):
            hv = A[a, b]
            kf = b - t * a - kmin
            k0 = int(math.floor(kf))
            if k0 < 0:
                k0 = 0
            if k0 > nk - 2:
                k0 = nk - 2
            f = kf - k0
            best = 0.0
            sw = 0.0
            sv = 0.0
            for q in range(2):
                k = k0 + q
                w = (1.0 - f) if q == 0 else f
                d = LD[k, a]
                if d > 0.0:
                    sv += w * (LH[k, a] - hv) / (d * step)
                    sw += w
            if sw > 0.0:
                best = max(sv / sw, 0.0)
            # near: the exact ray
            for s2 in range(1, 2 * NEAR + 1):
                u = 0.5 * s2
                h = _bil(A, a + sgn * u, b + sgn * t * u)
                sl = (h - hv) / (u * step)
                if sl > best:
                    best = sl
            R[a, b] = best
    if swap:
        return R.T.copy()
    return R


@njit(parallel=True, cache=True)
def _track(slope, elev, o_prev, o_cur, m_prev, rise, sset, lit_prev, changes, first):
    nx, ny = slope.shape
    for x in prange(nx):
        for y in range(ny):
            m = elev - math.atan(slope[x, y])
            lit = m > 0.0
            if first:
                if lit:
                    rise[x, y] = o_cur
                    sset[x, y] = 1.0
            else:
                lp = lit_prev[x, y]
                if lit != lp:
                    mp = m_prev[x, y]
                    oc = o_prev + (o_cur - o_prev) * (mp / (mp - m))
                    changes[x, y] += 1
                    if lit:
                        if rise[x, y] > 1.5:       # first time lit
                            rise[x, y] = oc
                        sset[x, y] = 1.0
                    else:
                        sset[x, y] = oc
            m_prev[x, y] = m
            lit_prev[x, y] = lit


def bake(H, spacing_in, K=64, match_sun=True, log=print):
    import horizon
    o_list = -np.cos(np.pi * np.arange(K) / (K - 1))   # dense near -1 and 1
    nx, ny = H.shape
    rise = np.full((nx, ny), 2.0, np.float32)           # 2: never lit yet
    sset = np.full((nx, ny), -1.0, np.float32)          # -1: never lit
    m_prev = np.zeros((nx, ny), np.float32)
    lit_prev = np.zeros((nx, ny), np.bool_)
    changes = np.zeros((nx, ny), np.int16)
    t0 = time.time()
    o_prev = o_list[0]
    for k, o in enumerate(o_list):
        d = horizon.sun_dir(float(o), match_sun)
        hl = math.hypot(d[0], d[1])
        elev = math.asin(max(-1.0, min(1.0, d[2])))
        slope = horizon_dir(H, d[0] / hl, d[1] / hl, spacing_in)
        _track(slope, elev, o_prev, float(o), m_prev, rise, sset, lit_prev, changes, k == 0)
        if k == 0:
            lit_first = lit_prev.astype(np.int32)
        o_prev = float(o)
        if k % 8 == 7:
            log(f"  terrain sun map: {k + 1}/{K} sun positions, {time.time() - t0:.0f} s")
    rise[rise > 1.5] = 1.0          # never lit: rise 1, set -1 (always shadow)
    land = H > 0.0
    # sunlit intervals = (changes + lit at the start + lit at the end) / 2
    n_lit = (changes.astype(np.int32) + lit_first + lit_prev.astype(np.int32)) // 2
    multi = float(np.mean(n_lit[land] > 1)) if land.any() else 0.0
    log(f"  terrain sun map: points with a second shadow interval (kept as one): {100 * multi:.2f}% of land")
    return rise, sset


def mip_chain(img):
    levels = [img.astype(np.float16)]
    cur = img.astype(np.float32)
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        h, w = cur.shape
        c = cur[:(h // 2) * 2 if h > 1 else 1, :(w // 2) * 2 if w > 1 else 1]
        if h > 1:
            c = 0.5 * (c[0::2] + c[1::2])
        if w > 1:
            c = 0.5 * (c[:, 0::2] + c[:, 1::2])
        cur = c
        levels.append(cur.astype(np.float16))
    return levels


def write_dds_r16f(path, levels):
    H, W = levels[0].shape
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x20000
    header = struct.pack("<4sIIIIIII11I", b"DDS ", 124, DDSD, H, W, W * 2, 0, len(levels), *([0] * 11))
    pixfmt = struct.pack("<IIIIIIII", 32, 0x4, 111, 0, 0, 0, 0, 0)        # FOURCC 111 = R16F
    caps = struct.pack("<IIIII", 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(header + pixfmt + caps)
        for lv in levels:
            f.write(np.ascontiguousarray(lv).tobytes())


def write(out_dir, rise, sset, origin, spacing, match_sun=True):
    """rise/sset [ix, iy] -> texture rows = y (row 0 south), columns: rise | gap | set."""
    nx, ny = rise.shape
    img = np.empty((ny, 2 * nx + GAP), np.float32)
    img[:, :nx] = rise.T
    img[:, nx:nx + GAP // 2] = rise.T[:, -1:]
    img[:, nx + GAP // 2:nx + GAP] = sset.T[:, :1]
    img[:, nx + GAP:] = sset.T
    tex_dir = os.path.join(out_dir, "textures", "interiorgi")
    os.makedirs(tex_dir, exist_ok=True)
    write_dds_r16f(os.path.join(tex_dir, "igi_terrain_sun.dds"), mip_chain(img))
    info = dict(origin=[float(origin[0]), float(origin[1])], spacing=float(spacing),
                size=[int(nx), int(ny)], gap=GAP, match_sun=bool(match_sun), version=1)
    with open(os.path.join(tex_dir, "igi_terrain_sun.json"), "w", encoding="utf-8") as f:
        json.dump(info, f)
    return img.shape


def run(lands, out_dir, spacing=128, K=64, match_sun=True, log=print):
    H, origin = world_heights(lands)
    log(f"terrain sun map: {len(lands)} land cells, {H.shape[0]} x {H.shape[1]} vertices")
    rise, sset = bake(H, 128.0, K, match_sun, log)
    step = max(1, int(round(spacing / 128.0)))
    while 2 * ((H.shape[0] - 1) // step + 1) + GAP > MAX_TEX:
        step *= 2
    if step > 1:
        rise = rise[::step, ::step].copy()
        sset = sset[::step, ::step].copy()
    shape = write(out_dir, rise, sset, origin, 128.0 * step, match_sun)
    mb = shape[0] * shape[1] * 2 * 4 / 3 / 1e6
    log(f"terrain sun map: {128 * step} units per texel, texture {shape[1]} x {shape[0]}, ~{mb:.0f} MB")


def load_lands(cfg_path):
    """LAND records of the content files in openmw.cfg, later files override
    (as game.Game does, without reading anything else)."""
    import game as game_mod
    import tes3
    cfg = game_mod.parse_openmw_cfg(cfg_path)
    lands = {}
    for name in cfg["content"]:
        if not name.lower().endswith((".esm", ".esp", ".omwaddon")) or name.lower().startswith("interiorgi"):
            continue
        path = game_mod.find_in_data(name, cfg["data"])
        if path is None:
            continue
        _, recs = tes3.read_plugin(path, cfg["encoding"])
        for r in recs:
            if r["type"] == "Land":
                if r["heights"] is None and r["grid"] in lands:
                    continue
                if r["heights"] is not None:
                    lands[r["grid"]] = r
    return lands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="mod folder")
    ap.add_argument("--cfg", required=True, help="user openmw.cfg")
    ap.add_argument("--spacing", type=int, default=128, choices=(128, 256))
    ap.add_argument("--positions", type=int, default=64)
    ap.add_argument("--no-match-sun", action="store_true")
    a = ap.parse_args()
    from bake_exteriors import read_match_sun
    match_sun = read_match_sun(a.cfg) and not a.no_match_sun
    print(f"match sunlight to sun: {match_sun}", flush=True)
    run(load_lands(a.cfg), a.out, a.spacing, a.positions, match_sun)
    # the exterior shaders switch the map on
    import sys
    import rebuild_shaders
    sys.argv = [sys.argv[0], "--out", a.out]
    rebuild_shaders.main()


if __name__ == "__main__":
    main()
