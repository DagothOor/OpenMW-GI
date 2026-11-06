"""Horizon maps: baked sun shadows for exteriors.

Morrowind's sun always moves along the same path (weather.cpp: towards the
sun ~ (400 o, -75, 400 - |400 o|), orbit o from -1 at sunrise to 1 at
sunset).  So whether a point sees the sun depends on one number only, the
orbit, and can be stored for every point once: the orbit at which the sun
comes out from behind the things around (rise) and the one at which it
disappears again (set).  At runtime the shader compares the current orbit
with the two numbers: a sun shadow for every time of day, of everything
static (terrain, buildings, rocks, trees), with no shadow map.

Stored on a fine grid of points (spacing h, 32 game units = about 45 cm by
default) near the surfaces only, in bricks of 4^3 points: for each point one
bit per sun position along the orbit (NSTEP = 31 positions from sunrise to
sunset): 1 = the sun is visible from there.  A point can see the sun in the
morning, lose it behind a house at noon and see it again in the evening;
two numbers (rise, set) could not hold that.
  R, G, B   bits of positions 0..23 (8 per channel)
  A         bits of positions 24..30 (7) + 128 = the point has data
The shader reads the bits of the two positions around the current sun and
blends them, and interpolates the 8 points around a surface point (soft
edges about one grid spacing wide).

Distance format (sdf=True, the default for new bakes): instead of one bit,
each point keeps for each sun position the signed distance to the shadow
edge (+ lit, - shadowed), in grid cells, clamped to +-SDF_MAX and stored in
4 bits.  The edge between two points is found by bisection with extra rays
(only towards the 26 neighbours with the other visibility); the distance
is the nearest crossing or the plane through the axis crossings.  The
visibility itself passes through back faces met within SDF_PASS cells (a
point under the ground gets the ground's visibility), so the field is
smooth across surfaces and the shader reads it at the surface point itself.  Interpolated, the
distance gives an edge at its real place between the points (no
staircase), and blended between two sun positions it moves smoothly.
4 bits x 31 positions = 4 RGBA8 texels per point ("pages", side by side
along x in the atlas): page p, channel c, low/high nibble = position
8 p + 2 c + 0/1; nibble q = 1..15 -> distance (q - 8) / 7 * SDF_MAX,
q = 0: no data (inside a wall).  Coarser grid (32 units) than the bit
format (16): the same edge quality takes 8x fewer points.

Moment format (fmt="moments"): a true horizon map along the sun's arc.
Each point keeps the orbit values at which the sun comes out or goes
behind something, up to EVT_MAX = 4 of them, one byte each (orbit -1..1
-> 1..254, 255 = unused, all four 0 = no data).  Before the first moment
the sun is below the horizon, so the moments alternate rise, set, rise,
set.  They are found from the 31 sampled positions and refined by
bisection along the arc (to ~0.1 deg); if there are more than four, the
shortest stretches of light or shadow inside the day are dropped first
(a pole's shadow running over the point), the long ones (dawn, the
shadow of a house, dusk) stay: measured on Caldera with 241 sun
positions, 0.065 % of point x time wrong.  The shader interpolates
between the grid points the signed time to the nearest moment (+ lit),
which is unbounded: the edge moves continuously however fast the
shadow runs, and a straight wall casts a straight edge.  The field is
read at the surface point itself (back faces passed as in the distance
format).  4 bytes per point, as the bit format.
"""
import math
import time

import numpy as np
from numba import njit, prange

from tracer import intersect

BR = 4            # points per brick edge
NSTEP = 31        # sun positions traced along the orbit (31 bits per point)
CELL = 8192.0
SDF_MAX = 1.5     # cells: distances are clamped to this
SDF_BISECT = 4    # bisection steps: the edge to 1/16 cell
SDF_PASS = 1.5    # cells: back faces this close are passed through (see _vis)
EVT_MAX = 4        # moments per point (moment format)
EVT_BISECT = 6     # bisection steps along the arc between two sampled positions
SDF_CONSISTENT = False  # consistent_sdf: measured worse on the box test, kept off
THIN_WIDTH = 1.25 # cells: a band of light or shadow narrower than this is "thin"


def sun_dir(o, match_sun=True):
    if match_sun:
        v = np.array([400.0 * o, -75.0, 400.0 - abs(400.0 * o)])
    else:
        v = np.array([400.0 * o, -75.0, 100.0])
    return v / np.linalg.norm(v)


def orbit_dirs(match_sun=True):
    o = np.linspace(-1.0, 1.0, NSTEP)
    return o, np.array([sun_dir(x, match_sun) for x in o])


def height_raster(lands, lo, hi):
    """Terrain heights on the 128-unit land grid over [lo, hi] (game units);
    -1e9 where there is no land.  Returns (array (nx, ny), origin)."""
    gx0 = int(math.floor(lo[0] / CELL)); gy0 = int(math.floor(lo[1] / CELL))
    gx1 = int(math.floor(hi[0] / CELL)); gy1 = int(math.floor(hi[1] / CELL))
    nx = (gx1 - gx0 + 1) * 64 + 1
    ny = (gy1 - gy0 + 1) * 64 + 1
    R = np.full((nx, ny), -1e9, np.float32)
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            land = lands.get((gx, gy))
            if land is None or land.get("heights") is None:
                continue
            H = np.asarray(land["heights"], np.float32)       # [iy, ix], 65 x 65
            ox = (gx - gx0) * 64; oy = (gy - gy0) * 64
            R[ox:ox + 65, oy:oy + 65] = H.T
    return R, np.array([gx0 * CELL, gy0 * CELL])


def heights_at(R, rorg, x, y):
    fx = np.clip((x - rorg[0]) / 128.0, 0, R.shape[0] - 1.001)
    fy = np.clip((y - rorg[1]) / 128.0, 0, R.shape[1] - 1.001)
    ix = fx.astype(np.int64); iy = fy.astype(np.int64)
    tx = fx - ix; ty = fy - iy
    return ((1 - tx) * (1 - ty) * R[ix, iy] + tx * (1 - ty) * R[ix + 1, iy]
            + (1 - tx) * ty * R[ix, iy + 1] + tx * ty * R[ix + 1, iy + 1])


@njit(cache=True)
def _tri_ranges(verts, tris, origin, h, dims, i):
    a = verts[tris[i, 0]]; b = verts[tris[i, 1]]; c = verts[tris[i, 2]]
    lo = np.empty(3, np.int64); hi = np.empty(3, np.int64)
    for k in range(3):
        mn = min(a[k], min(b[k], c[k])); mx = max(a[k], max(b[k], c[k]))
        lo[k] = max(int(math.floor((mn - origin[k]) / h)) - 1, 0)
        hi[k] = min(int(math.floor((mx - origin[k]) / h)) + 2, dims[k] - 1)
    return lo, hi


@njit(cache=True)
def mark_bricks(verts, tris, origin, h, dims, bdims):
    out = np.zeros((bdims[0], bdims[1], bdims[2]), np.uint8)
    for i in range(tris.shape[0]):
        lo, hi = _tri_ranges(verts, tris, origin, h, dims, i)
        if lo[0] > hi[0] or lo[1] > hi[1] or lo[2] > hi[2]:
            continue
        for bx in range(lo[0] // BR, hi[0] // BR + 1):
            for by in range(lo[1] // BR, hi[1] // BR + 1):
                for bz in range(lo[2] // BR, hi[2] // BR + 1):
                    out[bx, by, bz] = 1
    return out


@njit(cache=True)
def mark_points(verts, tris, origin, h, dims, bid, mask):
    """points within one spacing of a triangle's plane, inside its box"""
    for i in range(tris.shape[0]):
        lo, hi = _tri_ranges(verts, tris, origin, h, dims, i)
        if lo[0] > hi[0] or lo[1] > hi[1] or lo[2] > hi[2]:
            continue
        a = verts[tris[i, 0]]; b = verts[tris[i, 1]]; c = verts[tris[i, 2]]
        e1 = b - a; e2 = c - a
        nx = e1[1] * e2[2] - e1[2] * e2[1]
        ny = e1[2] * e2[0] - e1[0] * e2[2]
        nz = e1[0] * e2[1] - e1[1] * e2[0]
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl <= 0.0:
            continue
        nx /= nl; ny /= nl; nz /= nl
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    px = origin[0] + x * h - a[0]; py = origin[1] + y * h - a[1]; pz = origin[2] + z * h - a[2]
                    if abs(px * nx + py * ny + pz * nz) > 1.2 * h:
                        continue
                    k = bid[x // BR, y // BR, z // BR]
                    if k >= 0:
                        mask[k, x % BR, y % BR, z % BR] = 1


@njit(cache=True)
def _vis(px, py, pz, d, pass_len, verts, tris, uv, col, tmat, town, mat_tex, mat_flags, mat_thr, atlas,
         bmin, bmax, ba, bb, order, seed):
    """1 if the sun (direction d) is visible from the point.  Back faces of
    closed surfaces less than pass_len above the point (along their normal)
    are passed through: a point just
    behind a surface (under the ground, inside a wall's skin) gets the
    visibility of that surface's front side, so the field has no step at
    the surfaces themselves - only the shadows cast from further away.
    Front faces (things in front of the point) always block, so contact
    shadows at the foot of a wall stay."""
    ox = px; oy = py; oz = pz
    went = 0.0
    for k in range(8):
        t, tri, bu, bv = intersect(ox, oy, oz, d[0], d[1], d[2], 1e7, False,
                                   verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                   bmin, bmax, ba, bb, order, seed + 17 * k, town, -1)
        if tri < 0:
            return 1
        i0, i1, i2 = tris[tri, 0], tris[tri, 1], tris[tri, 2]
        e1x = verts[i1, 0] - verts[i0, 0]; e1y = verts[i1, 1] - verts[i0, 1]; e1z = verts[i1, 2] - verts[i0, 2]
        e2x = verts[i2, 0] - verts[i0, 0]; e2y = verts[i2, 1] - verts[i0, 1]; e2z = verts[i2, 2] - verts[i0, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        nd = nx * d[0] + ny * d[1] + nz * d[2]
        back = nd > 0.0 and (mat_flags[tmat[tri]] & 7) == 0
        # depth of the point under that surface (along its normal), not the
        # length along the ray: under a low sun the ray runs far under the ground
        depth = (went + t) * nd / max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-20)
        if not back or depth >= pass_len:
            return 0
        went += t + 0.05
        ox += d[0] * (t + 0.05); oy += d[1] * (t + 0.05); oz += d[2] * (t + 0.05)
    return 0


@njit(parallel=True, cache=True)
def trace_horizon(pts, sdirs, orbits, verts, tris, uv, col, tmat, town, mat_tex, mat_flags, mat_thr, atlas,
                  bmin, bmax, ba, bb, order, pass_len=0.0):
    P = pts.shape[0]
    S = sdirs.shape[0]
    out = np.zeros((P, 4), np.uint8)   # A < 128: no data (inside a wall)
    for p in prange(P):
        ox, oy, oz = pts[p, 0], pts[p, 1], pts[p, 2]
        # inside a solid object: most axis rays hit back faces
        nb = 0
        tback = 1e30
        for a in range(6):
            dx = 0.0; dy = 0.0; dz = 0.0
            if a == 0: dx = 1.0
            elif a == 1: dx = -1.0
            elif a == 2: dy = 1.0
            elif a == 3: dy = -1.0
            elif a == 4: dz = 1.0
            else: dz = -1.0
            t, tri, bu, bv = intersect(ox, oy, oz, dx, dy, dz, 1e7, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, p * 7 + a, town, -1)
            if tri < 0:
                continue
            i0, i1, i2 = tris[tri, 0], tris[tri, 1], tris[tri, 2]
            e1x = verts[i1, 0] - verts[i0, 0]; e1y = verts[i1, 1] - verts[i0, 1]; e1z = verts[i1, 2] - verts[i0, 2]
            e2x = verts[i2, 0] - verts[i0, 0]; e2y = verts[i2, 1] - verts[i0, 1]; e2z = verts[i2, 2] - verts[i0, 2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            if nx * dx + ny * dy + nz * dz > 0.0 and (mat_flags[tmat[tri]] & 7) == 0:
                nb += 1
                tback = min(tback, t)
        # distance format: a point in the skin under a surface (within
        # pass_len of its back side) keeps data, it carries the surface's
        # visibility (see _vis); deeper inside it is left out
        if nb >= 3 and not (pass_len > 0.0 and tback < pass_len):
            continue
        bits = 0
        for st in range(S):
            if sdirs[st, 2] <= 0.0:
                continue
            if pass_len > 0.0:
                if _vis(ox, oy, oz, sdirs[st], pass_len, verts, tris, uv, col, tmat, town, mat_tex, mat_flags,
                        mat_thr, atlas, bmin, bmax, ba, bb, order, p * 131 + st) == 1:
                    bits |= 1 << st
                continue
            t, tri, bu, bv = intersect(ox, oy, oz, sdirs[st, 0], sdirs[st, 1], sdirs[st, 2], 1e7, True,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, p * 131 + st, town, -1)
            if tri < 0:
                bits |= 1 << st
        out[p, 0] = bits & 255
        out[p, 1] = (bits >> 8) & 255
        out[p, 2] = (bits >> 16) & 255
        out[p, 3] = 128 | ((bits >> 24) & 127)
    return out


# the 26 neighbours of a grid point
_NB = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                if (x, y, z) != (0, 0, 0)], np.int64)


@njit(parallel=True, cache=True)
def trace_moments(pts, bits, valid, orbits, h, match_sun, verts, tris, uv, col, tmat, town,
                  mat_tex, mat_flags, mat_thr, atlas, bmin, bmax, ba, bb, order):
    """Moment format (see the module doc): (P, EVT_MAX) bytes."""
    P = pts.shape[0]
    S = orbits.shape[0]
    out = np.full((P, EVT_MAX), 9.0, np.float64)   # 9 = unused, nan = no data
    for p in prange(P):
        if not valid[p]:
            out[p, :] = np.nan
            continue
        # moments: between sampled positions where the bit changes
        mom = np.empty(64, np.float64)
        nm = 0
        prev = 0                      # dark before the first position (sun below)
        for st in range(S + 1):
            cur = ((bits[p] >> st) & 1) if st < S else 0
            if cur != prev and nm < 64:
                if st == 0 or st == S:
                    o = orbits[0] if st == 0 else orbits[S - 1]
                else:
                    lo = orbits[st - 1]; hi = orbits[st]
                    for it in range(EVT_BISECT):
                        m = 0.5 * (lo + hi)
                        v = 400.0 * m
                        dz = 400.0 - abs(v) if match_sun else 100.0
                        dl = math.sqrt(v * v + 75.0 * 75.0 + dz * dz)
                        d = np.array([v / dl, -75.0 / dl, dz / dl])
                        if d[2] <= 0.0:
                            vis = 0
                        else:
                            vis = _vis(pts[p, 0], pts[p, 1], pts[p, 2], d, SDF_PASS * h, verts, tris, uv, col,
                                       tmat, town, mat_tex, mat_flags, mat_thr, atlas, bmin, bmax, ba, bb, order,
                                       p * 991 + st * 13 + it)
                        if vis == prev:
                            lo = m
                        else:
                            hi = m
                    o = 0.5 * (lo + hi)
                mom[nm] = o
                nm += 1
                prev = cur
        # too many: merge the shortest stretch inside the day (between two
        # moments, not the first or the last) into its neighbours
        while nm > EVT_MAX:
            best = -1
            bl = 1e9
            for i in range(1, nm - 2):
                ln = mom[i + 1] - mom[i]
                if ln < bl:
                    bl = ln
                    best = i
            if best < 0:
                break
            for i in range(best, nm - 2):
                mom[i] = mom[i + 2]
            nm -= 2
        for i in range(EVT_MAX):
            if i < nm:
                out[p, i] = mom[i]
    return out


def moment_bytes(mf):
    """(P, EVT_MAX) orbit values (9 unused, nan no data) -> bytes"""
    q = np.clip(np.rint((mf * 0.5 + 0.5) * 255.0), 1, 254)
    q = np.where(mf > 2.0, 255, q)
    q = np.where(np.isnan(mf), 0, q)
    return q.astype(np.uint8)


@njit(parallel=True, cache=True)
def refine_sdf(pts, gi, bits, valid, bid, ptab, sdirs, h, nb, verts, tris, uv, col, tmat, town,
               mat_tex, mat_flags, mat_thr, atlas, bmin, bmax, ba, bb, order):
    """Signed distance (cells) to the shadow edge per point and sun position.
    bid[brick] = brick number or -1, ptab[brick number, lx, ly, lz] = point or -1.
    For every one of the 26 neighbours with the other visibility the
    crossing is found by bisection.  Distance: the smaller of the nearest
    crossing (26 directions: at most ~8 % too far) and the plane through
    the crossings on the three axes.
    Also returns the crossings towards the +x, +y, +z neighbours (fraction
    of the edge, -1 = none; for consistent_sdf) and per point the share of
    sun positions at which it lies in a band thinner than THIN_WIDTH cells
    along some axis (a crossing on both sides: a branch, a gap)."""
    P = pts.shape[0]
    S = sdirs.shape[0]
    out = np.zeros((P, S), np.float32)
    cr = np.full((P, S, 3), -1.0, np.float32)
    thin = np.zeros(P, np.float32)
    nbx, nby, nbz = bid.shape[0], bid.shape[1], bid.shape[2]
    for p in prange(P):
        if not valid[p]:
            continue
        nthin = 0
        nsun = 0
        for st in range(S):
            if sdirs[st, 2] > 0.0:
                nsun += 1
            vp = (bits[p] >> st) & 1
            tpos = np.full(3, 1e9)
            tneg = np.full(3, 1e9)
            tmin = 1e9
            for j in range(nb.shape[0]):
                q0 = gi[p, 0] + nb[j, 0]; q1 = gi[p, 1] + nb[j, 1]; q2 = gi[p, 2] + nb[j, 2]
                if q0 < 0 or q1 < 0 or q2 < 0:
                    continue
                b0 = q0 // BR; b1 = q1 // BR; b2 = q2 // BR
                if b0 >= nbx or b1 >= nby or b2 >= nbz:
                    continue
                k = bid[b0, b1, b2]
                if k < 0:
                    continue
                n = ptab[k, q0 % BR, q1 % BR, q2 % BR]
                if n < 0 or not valid[n]:
                    continue
                if ((bits[n] >> st) & 1) == vp:
                    continue
                L = math.sqrt(float(nb[j, 0] * nb[j, 0] + nb[j, 1] * nb[j, 1] + nb[j, 2] * nb[j, 2]))
                lo = 0.0; hi = 1.0
                for it in range(SDF_BISECT):
                    m = 0.5 * (lo + hi)
                    v = _vis(pts[p, 0] + nb[j, 0] * m * h, pts[p, 1] + nb[j, 1] * m * h, pts[p, 2] + nb[j, 2] * m * h,
                             sdirs[st], SDF_PASS * h, verts, tris, uv, col, tmat, town, mat_tex, mat_flags,
                             mat_thr, atlas, bmin, bmax, ba, bb, order, p * 977 + st * 31 + j * 5 + it)
                    if v == vp:
                        lo = m
                    else:
                        hi = m
                tf = max(0.5 * (lo + hi), 1.0 / 32.0)
                tc = tf * L
                tmin = min(tmin, tc)
                if L < 1.5:
                    for a in range(3):
                        if nb[j, a] > 0:
                            tpos[a] = tc
                            cr[p, st, a] = tf
                        elif nb[j, a] < 0:
                            tneg[a] = tc
            inv2 = 0.0
            isthin = False
            for a in range(3):
                ta = min(tpos[a], tneg[a])
                if ta < 1e8:
                    inv2 += 1.0 / (ta * ta)
                if tpos[a] + tneg[a] < THIN_WIDTH:
                    isthin = True
            if isthin:
                nthin += 1
            d = tmin
            if inv2 > 0.0:
                d = min(d, 1.0 / math.sqrt(inv2))
            d = min(d, SDF_MAX)
            out[p, st] = d if vp == 1 else -d
        thin[p] = nthin / max(nsun, 1)
    return out, cr, thin


@njit(parallel=True, cache=True)
def consistent_sdf(dist, cr, nbr, valid):
    """Adjust the distances so that the linear interpolation along every
    grid edge with a measured crossing changes sign exactly there.  A
    Euclidean distance field interpolated trilinearly rounds the corners of
    a shadow (the distance to a corner is a circle); with the crossings
    honoured the edge passes through the measured points on the cell edges
    and a corner is cut inside one cell at most.  For an edge p -> n with
    the crossing at t and the Euclidean difference D = d_n - d_p, the values
    -t D and (1 - t) D change sign at t and keep the slope; a point on
    several such edges takes their mean (and a little of its Euclidean
    value).  nbr[p, a] = the point at +1 on axis a, or -1."""
    P, S = dist.shape
    out = dist.copy()
    for st in prange(S):
        acc = np.zeros(P)
        cnt = np.zeros(P)
        for p in range(P):
            if not valid[p]:
                continue
            for a in range(3):
                t = cr[p, st, a]
                n = nbr[p, a]
                if t < 0.0 or n < 0:
                    continue
                D = dist[n, st] - dist[p, st]
                acc[p] += -t * D
                cnt[p] += 1.0
                acc[n] += (1.0 - t) * D
                cnt[n] += 1.0
        for p in range(P):
            if cnt[p] <= 0.0:
                continue
            d0 = dist[p, st]
            v = (acc[p] + 0.25 * d0) / (cnt[p] + 0.25)
            if d0 > 0.0:
                v = max(v, 0.02)
            else:
                v = min(v, -0.02)
            out[p, st] = min(max(v, -SDF_MAX), SDF_MAX)
    return out


def sdf_nibbles(dist, valid, thin):
    """(P, S) distances in cells -> (P, 16) bytes, see the module doc;
    nibble 31 (the last of page 3): thin share 0..15"""
    P, S = dist.shape
    q = np.clip(np.rint(dist / SDF_MAX * 7.0 + 8.0), 1, 15).astype(np.uint8)
    q32 = np.full((P, 32), 8, np.uint8)
    q32[:, :S] = q
    q32[:, 31] = np.clip(np.rint(thin * 15.0), 0, 15).astype(np.uint8)
    out = (q32[:, 0::2] | (q32[:, 1::2] << 4)).astype(np.uint8)   # (P, 16): byte j = positions 2j, 2j+1
    out[~valid] = 0
    return out


def bake_horizon(sc, lands, lo, hi, h=32.0, match_sun=True, sdf=False, log=print, keep_dist=False, moments=False):
    """Horizon data for the block [lo, hi] (x, y, game units).
    sdf: distance format, moments: moment format (see the module doc)."""
    passthrough = sdf or moments
    v = sc["verts"]
    inside = (v[:, 0] >= lo[0]) & (v[:, 0] <= hi[0]) & (v[:, 1] >= lo[1]) & (v[:, 1] <= hi[1])
    zlo = v[inside, 2].min() - h
    zhi = v[inside, 2].max() + h
    origin = np.array([lo[0], lo[1], zlo], np.float64)
    dims = np.array([int(math.ceil((hi[0] - lo[0]) / h)) + 1, int(math.ceil((hi[1] - lo[1]) / h)) + 1,
                     int(math.ceil((zhi - zlo) / h)) + 1], np.int64)
    bdims = (dims + BR - 1) // BR
    # triangles inside the block (with a margin of one point)
    tv = v[sc["tris"]]
    tmin = tv.min(1); tmax = tv.max(1)
    sel = ((tmax[:, 0] >= lo[0] - h) & (tmin[:, 0] <= hi[0] + h) &
           (tmax[:, 1] >= lo[1] - h) & (tmin[:, 1] <= hi[1] + h))
    tris = np.ascontiguousarray(sc["tris"][sel])
    t0 = time.time()
    bm = mark_bricks(v, tris, origin, h, dims, bdims)
    bid = np.full(bdims, -1, np.int64)
    nz = np.argwhere(bm > 0)
    bid[nz[:, 0], nz[:, 1], nz[:, 2]] = np.arange(len(nz))
    mask = np.zeros((len(nz), BR, BR, BR), np.uint8)
    mark_points(v, tris, origin, h, dims, bid, mask)
    k, x, y, z = np.nonzero(mask)
    gi = nz[k] * BR + np.stack([x, y, z], 1)
    pts = origin + gi * h
    # under the terrain: no data
    R, rorg = height_raster(lands, lo - CELL, hi + CELL)
    gh = heights_at(R, rorg, pts[:, 0], pts[:, 1])
    # (the distance format keeps the layer just under the ground: it carries
    # the ground's visibility, see _vis, so the shader can read at the surface)
    above = pts[:, 2] > gh - 2.0 - (SDF_PASS * h if passthrough else 0.0)
    gi = gi[above]; pts = pts[above]
    log(f"  horizon: {len(pts)} points, spacing {h:g} ({len(nz)} bricks, {time.time() - t0:.1f}s)")
    orbits, sd = orbit_dirs(match_sun)
    t0 = time.time()
    vals = trace_horizon(np.ascontiguousarray(pts), sd, orbits,
                         sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"], sc["town"],
                         sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                         sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"], SDF_PASS * h if passthrough else 0.0)
    log(f"  horizon traced in {time.time() - t0:.1f}s, "
        f"{float((vals[:, 3] >= 128).mean()) * 100:.0f} % of the points outside walls")
    if moments:
        valid = vals[:, 3] >= 128
        bits = (vals[:, 0].astype(np.int64) | (vals[:, 1].astype(np.int64) << 8) |
                (vals[:, 2].astype(np.int64) << 16) | ((vals[:, 3].astype(np.int64) & 127) << 24))
        t0 = time.time()
        mv = trace_moments(np.ascontiguousarray(pts), bits, valid, orbits, float(h), bool(match_sun),
                           sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"], sc["town"],
                           sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                           sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"])
        log(f"  horizon moments in {time.time() - t0:.1f}s")
        out = dict(origin=origin, spacing=float(h), dims=dims, idx=gi, vals=moment_bytes(mv), valid=valid, moments=True)
        if keep_dist:
            out["mf"] = mv
        return out
    if not sdf:
        return dict(origin=origin, spacing=float(h), dims=dims, idx=gi, vals=vals, sdf=False)
    valid = vals[:, 3] >= 128
    bits = (vals[:, 0].astype(np.int64) | (vals[:, 1].astype(np.int64) << 8) |
            (vals[:, 2].astype(np.int64) << 16) | ((vals[:, 3].astype(np.int64) & 127) << 24))
    bid32 = bid.astype(np.int32)
    ptab = np.full((len(nz), BR, BR, BR), -1, np.int32)
    kb = bid32[gi[:, 0] // BR, gi[:, 1] // BR, gi[:, 2] // BR]
    ptab[kb, gi[:, 0] % BR, gi[:, 1] % BR, gi[:, 2] % BR] = np.arange(len(gi), dtype=np.int32)
    t0 = time.time()
    dist, cr, thin = refine_sdf(np.ascontiguousarray(pts), np.ascontiguousarray(gi), bits, valid, bid32, ptab, sd,
                                float(h), _NB, sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"], sc["town"],
                                sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                                sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"])
    edge = float((np.abs(dist[valid]) < SDF_MAX).mean()) * 100 if valid.any() else 0.0
    nbr = np.full((len(gi), 3), -1, np.int64)
    for a in range(3):
        q = gi.copy(); q[:, a] += 1
        ok = np.all(q < bdims * BR, axis=1)
        kb = np.full(len(gi), -1, np.int64)
        kb[ok] = bid32[q[ok, 0] // BR, q[ok, 1] // BR, q[ok, 2] // BR]
        has = kb >= 0
        nbr[has, a] = ptab[kb[has], q[has, 0] % BR, q[has, 1] % BR, q[has, 2] % BR]
    if SDF_CONSISTENT:
        dist = consistent_sdf(dist, cr, nbr, valid)
    log(f"  horizon edges refined in {time.time() - t0:.1f}s ({edge:.1f} % of point/sun pairs near an edge, "
        f"{float((thin[valid] > 0.2).mean()) * 100:.1f} % of the points in thin features)")
    out = dict(origin=origin, spacing=float(h), dims=dims, idx=gi, vals=sdf_nibbles(dist, valid, thin),
               valid=valid, sdf=True)
    if keep_dist:
        out["dist"] = dist   # unquantized, for tests
    return out


def pack(hres):
    """-> indirection volume (Z,Y,X,4) uint8, atlas volume (Z,Y,X,4) uint8, info.
    Distance format: 4 texels (pages) per point side by side along x."""
    sdf = bool(hres.get("sdf"))
    ok = hres["valid"] if (sdf or hres.get("moments")) else hres["vals"][:, 3] >= 128
    gi, vals = hres["idx"][ok], hres["vals"][ok]
    bdims = (hres["dims"] + BR - 1) // BR
    b = gi // BR
    keys, inv = np.unique(b, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = max(len(keys), 1)
    ax = int(math.ceil(n ** (1.0 / 3.0))); ay = ax; az = int(math.ceil(n / (ax * ay)))
    if max(ax, ay, az) > 255:
        raise ValueError("horizon: too many bricks for one region, bake a smaller block")
    ind = np.zeros((bdims[0], bdims[1], bdims[2], 4), np.uint8)
    slot = np.stack([np.arange(len(keys)) % ax, (np.arange(len(keys)) // ax) % ay,
                     np.arange(len(keys)) // (ax * ay)], 1)
    ind[keys[:, 0], keys[:, 1], keys[:, 2], :3] = slot
    ind[keys[:, 0], keys[:, 1], keys[:, 2], 3] = 255
    pages = 4 if sdf else 1
    if ax * BR * pages > 2048:
        raise ValueError("horizon: atlas wider than 2048, bake a smaller block")
    atl = np.zeros((ax * BR * pages, ay * BR, az * BR, 4), np.uint8)
    a = slot[inv] * BR + (gi - b * BR)
    q = vals.astype(np.uint8)
    for pg in range(pages):
        atl[a[:, 0] * pages + pg, a[:, 1], a[:, 2]] = q[:, 4 * pg:4 * pg + 4]
    tr = lambda q: np.ascontiguousarray(np.transpose(q, (2, 1, 0, 3)))  # noqa: E731
    return tr(ind), tr(atl), dict(bdims=bdims, adims=np.array([ax * pages, ay, az]) * BR)
