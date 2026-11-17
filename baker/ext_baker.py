"""Exterior baking: light probes for a block of exterior cells.

Per probe, as L1 irradiance (the same convention as the interior probes:
E(n) = c0 + c1 . n, in the units of the core shaders):
  vsky   (4)        sky light that reaches the point directly, for a sky whose
                    irradiance on an open, upward facing surface is 1
                    (= A * vsky(n) at runtime, A = weather ambient colour);
                    a sky of the same brightness in every direction (clear)
  vsko   (4)        the same for an overcast sky (CIE: the zenith three times
                    as bright as the horizon), mixed in by the weather
  ssky   (3, 4)     same plus all bounces of sky light (RGB, the surfaces tint it)
  sun    (K, 3, 4)  bounced sun light only (no direct sun), per unit sun
                    irradiance, for K sun positions along the sun arc
                    (= sun colour * interpolate(sun, orbit) at runtime)
  dsun   (K)        direct sun visibility averaged over the probe's cell, for
                    leaves: the crown shades them as a volume
Direct sun on everything else comes from the engine (with its shadows).

Rays that leave the scene upwards see the sky; rays that leave it downwards
(past the edge of the loaded cells) see an open ground plane of albedo
GROUND_ALBEDO lit by the full sky and the unshadowed sun, the same model the
core shaders use without probes.
"""
import math
import time

import numpy as np
from numba import njit, prange

from tracer import intersect, rand01
from baker import (probe_dir, shade_hit, vis_moments, vis_weight, dilate_inplace, OCT)

GROUND_ALBEDO = 0.2
# overcast sky weight scale: with radiance K (1 + 2 cos(zenith)) the L1 of an
# open sky is c0 = K, c1.z = 7/6 K; K = 6/13 gives c0 + c1.z = 1 (an upward
# surface), as the clear sky's 0.5 + 0.5
OVC_K = 6.0 / 13.0
CELL = 8192.0


def sun_dirs(K, match_sunlight_to_sun=True):
    """Unit vectors towards the sun for K positions of Morrowind's sun orbit
    (weather.cpp: direction (-400 o, 75, -100); renderingmanager.cpp moves the
    light to the visible sun when 'match sunlight to sun' is on)."""
    orbits = np.linspace(-1.0, 1.0, K)
    out = np.zeros((K, 3))
    for k, o in enumerate(orbits):
        if match_sunlight_to_sun:
            v = np.array([400.0 * o, -75.0, 400.0 - abs(400.0 * o)])
        else:
            v = np.array([400.0 * o, -75.0, 100.0])
        out[k] = v / np.linalg.norm(v)
    return orbits, out


def terrain_height_fn(lands):
    def h(x, y):
        gx = int(math.floor(x / CELL)); gy = int(math.floor(y / CELL))
        land = lands.get((gx, gy))
        if land is None or land.get("heights") is None:
            return -1e9
        fx = (x - gx * CELL) / 128.0; fy = (y - gy * CELL) / 128.0
        ix = min(int(fx), 63); iy = min(int(fy), 63)
        tx = fx - ix; ty = fy - iy
        H = land["heights"]
        return ((1 - tx) * (1 - ty) * H[iy, ix] + tx * (1 - ty) * H[iy, ix + 1]
                + (1 - tx) * ty * H[iy + 1, ix] + tx * ty * H[iy + 1, ix + 1])
    return h


@njit(parallel=True, cache=True)
def classify_ext(probes, nrays, verts, tris, uv, col, tmat, town, mat_tex, mat_flags, mat_thr, atlas,
                 bmin, bmax, ba, bb, order):
    """fraction of back-face hits and distance to the nearest surface"""
    P = probes.shape[0]
    back = np.zeros(P, np.float32)
    near = np.full(P, 1e9, np.float32)
    for p in prange(P):
        nb = 0
        for i in range(nrays):
            dx, dy, dz = probe_dir(p, i, nrays)
            t, tri, bu, bv = intersect(probes[p, 0], probes[p, 1], probes[p, 2], dx, dy, dz, 1e7, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, p * 13 + i, town, -1)
            if tri < 0:
                continue
            near[p] = min(near[p], t)
            i0, i1, i2 = tris[tri, 0], tris[tri, 1], tris[tri, 2]
            e1x = verts[i1, 0] - verts[i0, 0]; e1y = verts[i1, 1] - verts[i0, 1]; e1z = verts[i1, 2] - verts[i0, 2]
            e2x = verts[i2, 0] - verts[i0, 0]; e2y = verts[i2, 1] - verts[i0, 1]; e2z = verts[i2, 2] - verts[i0, 2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            if nx * dx + ny * dy + nz * dz > 0.0 and (mat_flags[tmat[tri]] & 7) == 0:
                nb += 1
        back[p] = nb / nrays
    return back, near


@njit(parallel=True, cache=True)
def trace_ext(probes, ids, nrays, sdirs,
              verts, tris, uv, col, emis, tmat, town, mat_tex, mat_glow, mat_flags, mat_thr, atlas,
              bmin, bmax, ba, bb, order, acol, kalb):
    P = probes.shape[0]
    K = sdirs.shape[0]
    hit_pos = np.zeros((P, nrays, 3), np.float32)
    hit_nrm = np.zeros((P, nrays, 3), np.float32)
    hit_alb = np.zeros((P, nrays, 3), np.float32)
    hit_sun = np.zeros((P, nrays, K), np.uint8)      # direct sun: cos * visibility * 255
    hit_state = np.zeros((P, nrays), np.int8)        # 0 miss, 1 front, 2 back
    hit_t = np.full((P, nrays), np.inf, np.float32)
    vsky = np.zeros((P, 4), np.float32)
    vsko = np.zeros((P, 4), np.float32)
    for p in prange(P):
        buf = np.zeros(12)
        ox, oy, oz = probes[p, 0], probes[p, 1], probes[p, 2]
        g = ids[p]
        for i in range(nrays):
            dx, dy, dz = probe_dir(g, i, nrays)
            t, tri, bu, bv = intersect(ox, oy, oz, dx, dy, dz, 1e7, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, g * 7919 + i, town, -1)
            if tri < 0:
                if dz > 0.0:
                    vsky[p, 0] += 1.0
                    vsky[p, 1] += 2.0 * dx; vsky[p, 2] += 2.0 * dy; vsky[p, 3] += 2.0 * dz
                    # overcast: radiance ~ 1 + 2 cos(zenith angle), scaled so that
                    # an open, upward facing surface gets 1 as with vsky
                    wo = OVC_K * (1.0 + 2.0 * dz)
                    vsko[p, 0] += wo
                    vsko[p, 1] += 2.0 * wo * dx; vsko[p, 2] += 2.0 * wo * dy; vsko[p, 3] += 2.0 * wo * dz
                continue
            hit_t[p, i] = t
            back = shade_hit(tri, bu, bv, dx, dy, dz, verts, tris, uv, acol, emis, tmat, town,
                             mat_tex, mat_glow, mat_flags, atlas, kalb, buf)
            if back:
                hit_state[p, i] = 2
                continue
            hit_state[p, i] = 1
            for k in range(3):
                hit_pos[p, i, k] = buf[k]
                hit_nrm[p, i, k] = buf[3 + k]
                hit_alb[p, i, k] = buf[6 + k]
            px = buf[0] + buf[3] * 0.5; py = buf[1] + buf[4] * 0.5; pz = buf[2] + buf[5] * 0.5
            for k in range(K):
                cs = buf[3] * sdirs[k, 0] + buf[4] * sdirs[k, 1] + buf[5] * sdirs[k, 2]
                if cs <= 0.0:
                    continue
                t2, tri2, bu2, bv2 = intersect(px, py, pz, sdirs[k, 0], sdirs[k, 1], sdirs[k, 2], 1e7, True,
                                               verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                               bmin, bmax, ba, bb, order, (g * 7919 + i) * 17 + k, town, -1)
                if tri2 < 0:
                    hit_sun[p, i, k] = min(int(cs * 255.0 + 0.5), 255)
        for c in range(4):
            vsky[p, c] /= nrays
            vsko[p, c] /= nrays
    return hit_pos, hit_nrm, hit_alb, hit_sun, hit_state, hit_t, vsky, vsko


@njit(parallel=True, cache=True)
def sun_direct_vis(probes, ids, nsamp, spacing, sdirs, ground,
                   verts, tris, uv, col, tmat, town, mat_tex, mat_flags, mat_thr, atlas,
                   bmin, bmax, ba, bb, order):
    """Direct sun visibility averaged over the probe's cell: rays towards the
    sun from nsamp points spread over the cube of the cell.  Inside a tree
    crown this gives the share of sunlight the crown lets through at that
    place (leaves are alpha-tested, the gaps let light through), smooth like
    a volume instead of the shadow of single leaf cards.  Far from the camera,
    beyond the engine's shadow maps, it is the sun shadow of everything.
    Sample points below the terrain (ground[p] = terrain height under the
    probe) are lifted above it, they would see the underside of the ground."""
    P = probes.shape[0]
    K = sdirs.shape[0]
    out = np.zeros((P, K), np.float32)
    for p in prange(P):
        g = ids[p]
        for k in range(K):
            if sdirs[k, 2] <= 0.0:
                continue
            lit = 0
            for i in range(nsamp):
                jx = (rand01(g, i, 3 * k + 1) - 0.5) * spacing
                jy = (rand01(g, i, 3 * k + 2) - 0.5) * spacing
                jz = (rand01(g, i, 3 * k + 3) - 0.5) * spacing
                pz = max(probes[p, 2] + jz, ground[p] + 4.0)
                t, tri, bu, bv = intersect(probes[p, 0] + jx, probes[p, 1] + jy, pz,
                                           sdirs[k, 0], sdirs[k, 1], sdirs[k, 2], 1e7, True,
                                           verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                           bmin, bmax, ba, bb, order, (g * 31 + k) * 977 + i, town, -1)
                if tri < 0:
                    lit += 1
            out[p, k] = lit / nsamp
    return out


@njit(cache=True)
def grid_weights(px, py, pz, nx, ny, nz, origin, spacing, dims, valid, vis, cidx, wts):
    """the up to 8 probes used for a point and their weights (sum 1);
    returns how many"""
    qx = px + nx * 0.3 * spacing - origin[0]
    qy = py + ny * 0.3 * spacing - origin[1]
    qz = pz + nz * 0.3 * spacing - origin[2]
    fx = qx / spacing; fy = qy / spacing; fz = qz / spacing
    ix = int(math.floor(fx)); iy = int(math.floor(fy)); iz = int(math.floor(fz))
    tx = fx - ix; ty = fy - iy; tz = fz - iz
    n = 0
    wsum = 0.0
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
        if w <= 0.0:
            continue
        cidx[n, 0] = cx; cidx[n, 1] = cy; cidx[n, 2] = cz
        wts[n] = w
        wsum += w
        n += 1
    for j in range(n):
        wts[j] /= wsum
    return n


@njit(parallel=True, cache=True)
def gather_ext(ids, nrays, sdirs, hit_pos, hit_nrm, hit_alb, hit_sun, hit_state,
               origin, spacing, dims, coef, valid, vis, ground):
    """one bounce for all channels: 0 = sky, 1..K = sun positions.
    coef: (X,Y,Z,C,3,4).  Returns (P,C,3,4)."""
    P = hit_pos.shape[0]
    C = coef.shape[3]
    out = np.zeros((P, C, 3, 4), np.float32)
    for p in prange(P):
        cidx = np.zeros((8, 3), np.int64)
        wts = np.zeros(8)
        acc = np.zeros((C, 3, 4))
        e = np.zeros((C, 3))
        for i in range(nrays):
            dx, dy, dz = probe_dir(ids[p], i, nrays)
            st = hit_state[p, i]
            if st == 2:
                continue
            if st == 0:
                if dz > 0.0:
                    L = 1.0                     # sky (white, unit irradiance)
                    for ch in range(3):
                        acc[0, ch, 0] += L; acc[0, ch, 1] += L * dx; acc[0, ch, 2] += L * dy; acc[0, ch, 3] += L * dz
                else:
                    for c in range(C):
                        L = ground if c == 0 else ground * max(sdirs[c - 1, 2], 0.0)
                        for ch in range(3):
                            acc[c, ch, 0] += L; acc[c, ch, 1] += L * dx; acc[c, ch, 2] += L * dy; acc[c, ch, 3] += L * dz
                continue
            hx = hit_pos[p, i, 0]; hy = hit_pos[p, i, 1]; hz = hit_pos[p, i, 2]
            nx = hit_nrm[p, i, 0]; ny = hit_nrm[p, i, 1]; nz = hit_nrm[p, i, 2]
            n = grid_weights(hx, hy, hz, nx, ny, nz, origin, spacing, dims, valid, vis, cidx, wts)
            for c in range(C):
                for ch in range(3):
                    v = 0.0
                    for j in range(n):
                        cf = coef[cidx[j, 0], cidx[j, 1], cidx[j, 2], c, ch]
                        v += wts[j] * max(cf[0] + cf[1] * nx + cf[2] * ny + cf[3] * nz, 0.0)
                    e[c, ch] = v
            for c in range(C):
                direct = 0.0 if c == 0 else hit_sun[p, i, c - 1] * (1.0 / 255.0)
                for ch in range(3):
                    L = hit_alb[p, i, ch] * (e[c, ch] + direct)
                    acc[c, ch, 0] += L; acc[c, ch, 1] += L * dx; acc[c, ch, 2] += L * dy; acc[c, ch, 3] += L * dz
        for c in range(C):
            for ch in range(3):
                out[p, c, ch, 0] = acc[c, ch, 0] / nrays
                out[p, c, ch, 1] = 2.0 * acc[c, ch, 1] / nrays
                out[p, c, ch, 2] = 2.0 * acc[c, ch, 2] / nrays
                out[p, c, ch, 3] = 2.0 * acc[c, ch, 3] / nrays
    return out


def bake_exterior(sc, lands, grids, spacing=128.0, nrays=128, bounces=3, K=9, match_sun=True,
                  albedo_scale=1.0, height_above=1536.0, log=print):
    gx = [g[0] for g in grids]; gy = [g[1] for g in grids]
    lo = np.array([min(gx) * CELL, min(gy) * CELL])
    hi = np.array([(max(gx) + 1) * CELL, (max(gy) + 1) * CELL])
    th = terrain_height_fn(lands)
    # vertical range: lowest terrain .. highest geometry inside the block
    v = sc["verts"]
    inside = (v[:, 0] >= lo[0]) & (v[:, 0] <= hi[0]) & (v[:, 1] >= lo[1]) & (v[:, 1] <= hi[1])
    zlo = v[inside, 2].min() - spacing
    zhi = v[inside, 2].max() + spacing
    dims = np.array([int(math.ceil((hi[0] - lo[0]) / spacing)) + 1, int(math.ceil((hi[1] - lo[1]) / spacing)) + 1,
                     int((zhi - zlo) / spacing) + 2])
    origin = np.array([lo[0], lo[1], zlo])
    X, Y, Z = dims
    # candidate probes: above the terrain, at most height_above over it
    xs = origin[0] + np.arange(X) * spacing
    ys = origin[1] + np.arange(Y) * spacing
    zs = origin[2] + np.arange(Z) * spacing
    H = np.array([[th(x, y) for y in ys] for x in xs])
    # up to height_above over the ground or the water surface (0), whichever
    # is higher, but always up to the top of the geometry: tall buildings
    # standing in water (Vivec) reach far above the sea bed; probes far
    # from any surface are dropped by the classification below anyway
    top = np.maximum(np.maximum(H, 0.0) + height_above, zhi)
    cand = (zs[None, None, :] > H[:, :, None] + 8.0) & (zs[None, None, :] < top[:, :, None])
    cidx = np.nonzero(cand.ravel())[0]
    gxx, gyy, gzz = np.meshgrid(xs, ys, zs, indexing="ij")
    allp = np.stack([gxx, gyy, gzz], -1).reshape(-1, 3)
    probes = allp[cidx]
    log(f"  grid {tuple(dims)}, {len(probes)} candidate probes above ground, spacing {spacing}")
    geo = (sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"], sc["town"],
           sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
           sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"])
    t0 = time.time()
    back, near = classify_ext(probes, 32, *geo)
    keep = (back < 0.15) & (near < 3.0 * spacing)
    # Probes stuck inside walls are moved into nearby free space (up to 0.45
    # of the spacing, as in DDGI): passages narrower than the probe spacing
    # (Vivec's tunnels) would otherwise have no probe at all and fall back to
    # the open sky model.  The offset is stored and used by the shader.
    offs = np.zeros((len(probes), 3))
    stuck = np.nonzero((~keep) & (near < 3.0 * spacing))[0]
    if len(stuck):
        dirs = [np.array(d, float) for d in
                [(0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1),
                 (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1)]]
        cand_off = []
        for r in (0.25, 0.45):
            for d in dirs:
                cand_off.append(d / np.linalg.norm(d) * r)
        left = stuck.copy()
        for o in cand_off:
            if len(left) == 0:
                break
            pts = probes[left] + o * spacing
            b2, n2 = classify_ext(pts, 32, *geo)
            ok = (b2 < 0.15) & (n2 < 3.0 * spacing) & (n2 > 0.1 * spacing)
            offs[left[ok]] = o
            keep[left[ok]] = True
            left = left[~ok]
        log(f"  moved {len(stuck) - len(left)} of {len(stuck)} probes out of walls")
    ids = cidx[keep].astype(np.int64)
    pos = probes[keep] + offs[keep] * spacing
    valid = np.zeros(X * Y * Z, np.uint8)
    valid[ids] = 1
    valid = valid.reshape(X, Y, Z)
    log(f"  valid probes: {len(ids)} ({time.time() - t0:.1f}s)")

    orbits, sd = sun_dirs(K, match_sun)
    t0 = time.time()
    hp, hn, ha, hs_, hst, ht, vsky, vsko = trace_ext(
        pos, ids, nrays, sd,
        sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["emis"], sc["tmat"], sc["town"],
        sc["mat_tex"], sc["mat_glow"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
        sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"], sc["acol"], sc["mat_kalb"] * float(albedo_scale))
    log(f"  traced in {time.time() - t0:.1f}s")
    vflat = vis_moments(ids, nrays, ht, float(spacing))

    def scatter(a, shape):
        full = np.zeros((valid.size,) + shape, np.float32)
        full[ids] = a.reshape((len(ids),) + shape)
        return full.reshape(tuple(dims) + shape)

    vis = scatter(vflat, (OCT * OCT,))
    C = 1 + K
    # One grid array, updated in place: a bounce reads only valid probes
    # (grid_weights), so the probes inside walls are filled once at the end.
    # (Copying the grid per bounce needed 5 GB per copy for 6x6 cells.)
    coef = np.zeros((X, Y, Z, C, 3, 4), np.float32)
    cflat = coef.reshape(-1, C, 3, 4)
    for b in range(bounces):
        t0 = time.time()
        flat = gather_ext(ids, nrays, sd, hp, hn, ha, hs_, hst, origin, float(spacing), dims, coef, valid, vis,
                          GROUND_ALBEDO)
        cflat[ids] = flat
        del flat
        log(f"  bounce {b + 1}: mean sky {cflat[ids, 0, 1, 0].mean():.3f} "
            f"sun(noon) {cflat[ids, 1 + K // 2, 1, 0].mean():.3f} ({time.time() - t0:.1f}s)")
    dilate_inplace(coef, valid)
    vs = scatter(vsky, (4,))
    dilate_inplace(vs, valid)
    vo = scatter(vsko, (4,))
    dilate_inplace(vo, valid)
    t0 = time.time()
    hcol = np.repeat(H[:, :, None], Z, axis=2).ravel()[ids].astype(np.float64)
    dv = sun_direct_vis(pos, ids, 32, float(spacing), sd, hcol,
                        sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"], sc["town"],
                        sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                        sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"])
    dsun = scatter(dv, (K,))
    dilate_inplace(dsun, valid)
    log(f"  direct sun visibility of the cells ({time.time() - t0:.1f}s)")
    filled = valid.astype(bool)
    for _ in range(4):
        f = filled.copy()
        f[1:] |= filled[:-1]; f[:-1] |= filled[1:]
        f[:, 1:] |= filled[:, :-1]; f[:, :-1] |= filled[:, 1:]
        f[:, :, 1:] |= filled[:, :, :-1]; f[:, :, :-1] |= filled[:, :, 1:]
        filled = f
    poff = np.zeros((X, Y, Z, 4), np.float32)
    poff.reshape(-1, 4)[ids, :3] = offs[keep]
    return dict(origin=origin, spacing=float(spacing), dims=dims, valid=valid, filled=filled, vis=vis, poff=poff,
                vsky=vs, vsko=vo, ssky=coef[:, :, :, 0], sun=coef[:, :, :, 1:], dsun=dsun, orbits=orbits, sun_dirs=sd)
