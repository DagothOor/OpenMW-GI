"""Irradiance probes for one interior cell.

Units ("display linear"): an irradiance of 1.0 lights a surface so that
the engine would show its texture unchanged.  A point light of colour c
(0..1, sRGB-encoded as in the ESM) is converted to a physical point source
with linear colour c^2.2 and intensity I chosen so that at half its radius
the physical irradiance equals the engine's (lighting.glsl attenuation):
    I = d0^2 * att(d0)^2.2,   d0 = r / 2,   att(d) = 1/(k_c + k_l d + k_q d^2)
Physical light then falls off as 1/d^2 with no radius cut-off.

Stored per probe (all L1, i.e. E(n) = c0 + c1 . n):
  * E_ind   RGB   light arriving from surfaces: every bounce + emissive
                  surfaces that are not part of a lamp
  * D_sh    lum   direct light from lamps, with shadows
  * D_un    lum   the same without shadows
The post shader recomputes unshadowed direct light per pixel from the
engine's light list and multiplies it by S = D_sh/D_un.
"""
import math

import numpy as np
from numba import njit, prange

from tracer import intersect, rand01, tex_fetch

# Window light (prep.MAT_WINDOW glass): what a ray from inside sees through
# the glass is the sky (above the horizon) or the sunlit-less ground (below),
# in units of a sky whose irradiance on an open upward surface is 1 (as the
# exterior probes' vsky); the game multiplies by the current sky colour.
MAT_WINDOW = 8
WIN_T = 0.7          # light let through by the (leaded, greenish) glass
WIN_GROUND = 0.2     # ground below the horizon: albedo * sky irradiance 1

# InteriorGI.esp switches the engine flicker off (constant full brightness);
# the post shader adds a mild flicker with time average 1.
FLICKER_MEAN_LINEAR = 1.0
GAMMA = 2.2


# --------------------------------------------------------------------------
# lights
# --------------------------------------------------------------------------
def light_arrays(lights, att):
    """att: dict with constant/linear/quadratic settings from the fallback
    values in openmw.cfg (components/sceneutil/lightutil.cpp)."""
    n = len(lights)
    pos = np.zeros((n, 3)); inten = np.zeros((n, 3)); lum = np.zeros(n)
    for i, L in enumerate(lights):
        r = L["radius"]
        kc, kl, kq = engine_attenuation(r, att)
        d0 = 0.5 * r
        a0 = 1.0 / (kc + kl * d0 + kq * d0 * d0)
        I = d0 * d0 * a0 ** GAMMA
        if L.get("phys_intensity") is not None:
            pos[i] = L["pos"]
            inten[i] = L["phys_intensity"]
            lum[i] = 0.2126 * inten[i, 0] + 0.7152 * inten[i, 1] + 0.0722 * inten[i, 2]
            continue
        if L.get("flame_int") is not None:     # physical flame (flames.py)
            pos[i] = L["pos"]
            inten[i] = L["flame_int"]
            lum[i] = 0.2126 * inten[i, 0] + 0.7152 * inten[i, 1] + 0.0722 * inten[i, 2]
            continue
        c = np.power(L["color"], GAMMA)
        if L.get("negative"):
            c = c * 0.0       # physically there is no negative light
        if L.get("flicker"):
            c = c * FLICKER_MEAN_LINEAR
        pos[i] = L["pos"]
        inten[i] = c * I
        lum[i] = 0.2126 * inten[i, 0] + 0.7152 * inten[i, 1] + 0.0722 * inten[i, 2]
    return pos, inten, lum


FLICKER_MEAN_SRGB = 1.0  # engine flicker is off (see InteriorGI.esp)


def engine_light_arrays(lights, att):
    """Data for lights the post shader cannot see (empty or negative lights,
    see lightmanager.cpp): their engine lighting is baked into the probes.
    Returns pp mask (True = visible to the shader), signed engine colour,
    attenuation constants and radius."""
    n = len(lights)
    pp = np.zeros(n, np.int32)
    col = np.zeros((n, 3)); k = np.zeros((n, 3)); rad = np.zeros(n)
    for i, L in enumerate(lights):
        pp[i] = 0 if (L.get("empty") or L.get("negative")) else 1
        c = np.array(L["color"], float)
        if L.get("flicker"):
            c = c * FLICKER_MEAN_SRGB
        c = np.power(c, GAMMA)          # the core shaders light in linear units
        if L.get("negative"):
            c = -c
        col[i] = c
        k[i] = engine_attenuation(L["radius"], att)
        rad[i] = L["radius"]
    return pp, col, k, rad


def engine_attenuation(radius, att):
    kc = kl = kq = 0.0
    if att["use_constant"]:
        kc = att["constant"]
    if att["use_linear"]:
        kl = att["linear"] if att["linear_method"] == 0 else 0.01
        r = radius * att["linear_mult"]
        if r > 0 and att["linear_method"] in (1, 2):
            kl = att["linear"] / r ** att["linear_method"]
    if att["use_quadratic"] and not att["out_quad_in_lin"]:
        kq = att["quadratic"] if att["quadratic_method"] == 0 else 0.01
        r = radius * att["quadratic_mult"]
        if r > 0 and att["quadratic_method"] in (1, 2):
            kq = att["quadratic"] / r ** att["quadratic_method"]
    if kc == 0 and kl == 0 and kq == 0:
        kc = 1.0
    return kc, kl, kq


def attenuation_from_fallback(fb):
    g = lambda k, d: fb.get("LightAttenuation_" + k, d)  # noqa: E731
    return dict(
        use_constant=int(float(g("UseConstant", 0))), constant=float(g("ConstantValue", 0)),
        use_linear=int(float(g("UseLinear", 1))), linear=float(g("LinearValue", 3)),
        linear_method=int(float(g("LinearMethod", 1))), linear_mult=float(g("LinearRadiusMult", 1)),
        use_quadratic=int(float(g("UseQuadratic", 0))), quadratic=float(g("QuadraticValue", 16)),
        quadratic_method=int(float(g("QuadraticMethod", 2))),
        quadratic_mult=float(g("QuadraticRadiusMult", 1)),
        out_quad_in_lin=int(float(g("OutQuadInLin", 0))))


# --------------------------------------------------------------------------
# ray directions: spherical Fibonacci, randomly rotated per probe
# --------------------------------------------------------------------------
@njit(cache=True, inline="always")
def probe_dir(p, i, n):
    golden = 2.399963229728653
    z = 1.0 - (2.0 * i + 1.0) / n
    r = math.sqrt(max(0.0, 1.0 - z * z))
    phi = golden * i
    x = r * math.cos(phi)
    y = r * math.sin(phi)
    # per-probe random rotation (axis-angle from hash)
    a = rand01(p, 1, 3) * 6.283185307179586
    b = math.acos(2.0 * rand01(p, 2, 5) - 1.0)
    g = rand01(p, 3, 7) * 6.283185307179586
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    # Rz(a) Ry(b) Rz(g)
    x1 = cg * x - sg * y
    y1 = sg * x + cg * y
    z1 = z
    x2 = cb * x1 + sb * z1
    y2 = y1
    z2 = -sb * x1 + cb * z1
    return ca * x2 - sa * y2, sa * x2 + ca * y2, z2


# --------------------------------------------------------------------------
# surface shading helpers
# --------------------------------------------------------------------------
@njit(cache=True)
def shade_hit(tri, bu, bv, dx, dy, dz, verts, tris, uv, acol, emis, tmat, town,
              mat_tex, mat_glow, mat_flags, atlas, kalb, out):
    """Fill out = [px,py,pz, nx,ny,nz, albedo rgb, emission rgb]; returns
    0 for a front face, 1 for a back face of a one-sided surface."""
    i0, i1, i2 = tris[tri, 0], tris[tri, 1], tris[tri, 2]
    w = 1.0 - bu - bv
    for k in range(3):
        out[k] = w * verts[i0, k] + bu * verts[i1, k] + bv * verts[i2, k]
    e1x = verts[i1, 0] - verts[i0, 0]; e1y = verts[i1, 1] - verts[i0, 1]; e1z = verts[i1, 2] - verts[i0, 2]
    e2x = verts[i2, 0] - verts[i0, 0]; e2y = verts[i2, 1] - verts[i0, 1]; e2z = verts[i2, 2] - verts[i0, 2]
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-30
    nx /= nl; ny /= nl; nz /= nl
    m = tmat[tri]
    back = 0
    if nx * dx + ny * dy + nz * dz > 0.0:
        if mat_flags[m] & 4 or mat_flags[m] & 3:
            nx = -nx; ny = -ny; nz = -nz      # two-sided or alpha card
        else:
            back = 1
    out[3] = nx; out[4] = ny; out[5] = nz
    u = w * uv[i0, 0] + bu * uv[i1, 0] + bv * uv[i2, 0]
    v = w * uv[i0, 1] + bu * uv[i1, 1] + bv * uv[i2, 1]
    for c in range(3):
        t = tex_fetch(atlas, mat_tex[m], u, v, c)
        vc = w * acol[i0, c] + bu * acol[i1, c] + bv * acol[i2, c]
        out[6 + c] = min(kalb[m] * (min(t * vc, 1.0)) ** 2.2, 0.9)
        e = 0.0
        if town[tri] < 0:  # emission of lamp shades is already the lamp's light
            ve = w * emis[i0, c] + bu * emis[i1, c] + bv * emis[i2, c]
            e = (t * ve) ** 2.2
            if mat_glow[m] >= 0:
                e += tex_fetch(atlas, mat_glow[m], u, v, c) ** 2.2
        out[9 + c] = e
    return back


@njit(cache=True)
def direct_light(px, py, pz, nx, ny, nz, lpos, linten, lum, cutoff, shadows,
                 verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                 bmin, bmax, ba, bb, order, town, seed, out_rgb):
    """Physical direct irradiance at a surface point (with normal)."""
    out_rgb[0] = 0.0; out_rgb[1] = 0.0; out_rgb[2] = 0.0
    for l in range(lpos.shape[0]):
        lx = lpos[l, 0] - px; ly = lpos[l, 1] - py; lz = lpos[l, 2] - pz
        d2 = lx * lx + ly * ly + lz * lz
        if lum[l] < cutoff * d2:
            continue
        d = math.sqrt(d2)
        lx /= d; ly /= d; lz /= d
        cs = nx * lx + ny * ly + nz * lz
        if cs <= 0.0:
            continue
        if shadows:
            t, tri, bu, bv = intersect(px + nx * 0.5, py + ny * 0.5, pz + nz * 0.5, lx, ly, lz, d - 1.0, True,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, seed * 31 + l, town, l)
            if tri >= 0:
                continue
        f = cs / d2
        out_rgb[0] += linten[l, 0] * f
        out_rgb[1] += linten[l, 1] * f
        out_rgb[2] += linten[l, 2] * f


@njit(cache=True)
def direct_light_share(px, py, pz, nx, ny, nz, ax, ay, az, lpos, linten, lum, cutoff,
                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                       bmin, bmax, ba, bb, order, town, seed, out_rgb, slot_of, srow):
    """direct_light with shadows, plus per lamp the luminance it sends on
    from this surface (albedo a): srow[slot] for the shader's baked lamps,
    srow[-1] the total of all lamps."""
    out_rgb[0] = 0.0; out_rgb[1] = 0.0; out_rgb[2] = 0.0
    ns = srow.shape[0] - 1
    for l in range(lpos.shape[0]):
        lx = lpos[l, 0] - px; ly = lpos[l, 1] - py; lz = lpos[l, 2] - pz
        d2 = lx * lx + ly * ly + lz * lz
        if lum[l] < cutoff * d2:
            continue
        d = math.sqrt(d2)
        lx /= d; ly /= d; lz /= d
        cs = nx * lx + ny * ly + nz * lz
        if cs <= 0.0:
            continue
        t, tri, bu, bv = intersect(px + nx * 0.5, py + ny * 0.5, pz + nz * 0.5, lx, ly, lz, d - 1.0, True,
                                   verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                   bmin, bmax, ba, bb, order, seed * 31 + l, town, l)
        if tri >= 0:
            continue
        f = cs / d2
        r = linten[l, 0] * f; g = linten[l, 1] * f; b = linten[l, 2] * f
        out_rgb[0] += r
        out_rgb[1] += g
        out_rgb[2] += b
        y = 0.2126 * ax * r + 0.7152 * ay * g + 0.0722 * az * b
        if y > 0.0:
            s = slot_of[l]
            if s >= 0 and s < ns:
                srow[s] += y
            srow[ns] += y


# --------------------------------------------------------------------------
# pass 1: trace all probe rays once, cache what the bounce iterations need
# --------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def trace_probes(probes, ids, nrays, lpos, linten, lum, cutoff, pp, ecol, ek, erad,
                 verts, tris, uv, col, emis, tmat, town, mat_tex, mat_glow, mat_flags, mat_thr, atlas,
                 bmin, bmax, ba, bb, order, acol, kalb, slot_of, nslots):
    P = probes.shape[0]
    hit_pos = np.zeros((P, nrays, 3), np.float32)
    hit_nrm = np.zeros((P, nrays, 3), np.float32)
    hit_alb = np.zeros((P, nrays, 3), np.float32)
    hit_l0 = np.zeros((P, nrays, 3), np.float32)     # emission + albedo * direct
    hit_state = np.zeros((P, nrays), np.int8)        # 0 miss, 1 front, 2 back
    hit_t = np.full((P, nrays), np.inf, np.float32)  # distance to first hit (front or back)
    hit_win = np.zeros((P, nrays), np.float32)       # sky radiance seen through window glass
    backfrac = np.zeros(P, np.float32)
    dsh = np.zeros((P, 4), np.float32)               # shader-visible lights, shadowed
    dun = np.zeros((P, 4), np.float32)               # shader-visible lights, unshadowed
    dext = np.zeros((P, 3, 4), np.float32)           # physical direct of hidden lights
    leng = np.zeros((P, 3, 4), np.float32)           # engine light of hidden lights
    # light the probe gets after one bounce, per baked lamp (shadow slot) and
    # in total (last column): which lamps its bounced light comes from
    share = np.zeros((P, nslots + 1), np.float32)
    for p in prange(P):
        buf = np.zeros(12)
        drgb = np.zeros(3)
        ox, oy, oz = probes[p, 0], probes[p, 1], probes[p, 2]
        g = ids[p]
        nback = 0
        for i in range(nrays):
            dx, dy, dz = probe_dir(g, i, nrays)
            t, tri, bu, bv = intersect(ox, oy, oz, dx, dy, dz, 1e7, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, g * 7919 + i, town, -1)
            if tri < 0:
                continue
            hit_t[p, i] = t
            back = shade_hit(tri, bu, bv, dx, dy, dz, verts, tris, uv, acol, emis, tmat, town,
                             mat_tex, mat_glow, mat_flags, atlas, kalb, buf)
            if back:
                hit_state[p, i] = 2
                nback += 1
                continue
            hit_state[p, i] = 1
            if mat_flags[tmat[tri]] & MAT_WINDOW:
                hit_win[p, i] = WIN_T * (1.0 if dz > 0.0 else WIN_GROUND)
            for k in range(3):
                hit_pos[p, i, k] = buf[k]
                hit_nrm[p, i, k] = buf[3 + k]
                hit_alb[p, i, k] = buf[6 + k]
            direct_light_share(buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], buf[8],
                               lpos, linten, lum, cutoff,
                               verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                               bmin, bmax, ba, bb, order, town, g * 7919 + i, drgb, slot_of, share[p])
            for k in range(3):
                hit_l0[p, i, k] = buf[9 + k] + buf[6 + k] * drgb[k]
        backfrac[p] = nback / nrays
        # light at the probe, as L1 of the clamped cosine: e * (1/4 + 1/2 n.l)
        for l in range(lpos.shape[0]):
            lx = lpos[l, 0] - ox; ly = lpos[l, 1] - oy; lz = lpos[l, 2] - oz
            d2 = lx * lx + ly * ly + lz * lz
            d = math.sqrt(d2)
            lx /= d; ly /= d; lz /= d
            if pp[l] == 0:
                # engine lighting of lights the shader cannot see (signed, no shadow)
                if d < 2.0 * erad[l]:
                    # InteriorGI core shaders: I = d0^2 * att(d0)^2.2, I / d^2, fade r..2r
                    d0 = 0.5 * erad[l]
                    a0 = 1.0 / (ek[l, 0] + ek[l, 1] * d0 + ek[l, 2] * d0 * d0)
                    ill = d0 * d0 * a0 ** 2.2 / max(d2, 1.0)
                    x = min(max(d / erad[l] - 1.0, 0.0), 1.0)
                    x = 1.0 - x * x
                    x = 1.0 - x * x
                    ill *= 1.0 - x
                    for c in range(3):
                        e = ecol[l, c] * ill
                        leng[p, c, 0] += 0.25 * e
                        leng[p, c, 1] += 0.5 * e * lx; leng[p, c, 2] += 0.5 * e * ly; leng[p, c, 3] += 0.5 * e * lz
            if lum[l] < cutoff * d2:
                continue
            t, tri, bu, bv = intersect(ox, oy, oz, lx, ly, lz, d - 1.0, True,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, g * 104729 + l, town, l)
            vis = tri < 0
            if pp[l] == 1:
                e = lum[l] / d2
                dun[p, 0] += 0.25 * e
                dun[p, 1] += 0.5 * e * lx; dun[p, 2] += 0.5 * e * ly; dun[p, 3] += 0.5 * e * lz
                if vis:
                    dsh[p, 0] += 0.25 * e
                    dsh[p, 1] += 0.5 * e * lx; dsh[p, 2] += 0.5 * e * ly; dsh[p, 3] += 0.5 * e * lz
            elif vis:
                # physical direct light of hidden lights goes into E_ind
                for c in range(3):
                    e = linten[l, c] / d2
                    dext[p, c, 0] += 0.25 * e
                    dext[p, c, 1] += 0.5 * e * lx; dext[p, c, 2] += 0.5 * e * ly; dext[p, c, 3] += 0.5 * e * lz
    return hit_pos, hit_nrm, hit_alb, hit_l0, hit_state, hit_t, backfrac, dsh, dun, dext, leng, share, hit_win


# --------------------------------------------------------------------------
# probe visibility (as in DDGI): per probe, mean and mean square of the
# distance to the nearest surface, on a small octahedral map of directions.
# A probe is used for a point only if the point is not behind that surface
# (Chebyshev test), so light does not leak through walls and floors.
# --------------------------------------------------------------------------
OCT = 8          # octahedral map OCT x OCT per probe
VIS_SHARP = 30.0 # cosine power of the ray -> texel filter
VIS_SOFT = 0.15  # soft edge of the depth test, in probe spacings


@njit(cache=True)
def oct_uv(x, y, z):
    """direction -> continuous octahedral coordinates in [0, OCT)"""
    s = abs(x) + abs(y) + abs(z)
    u = x / s
    v = y / s
    if z < 0.0:
        uu = (1.0 - abs(v)) * (1.0 if u >= 0.0 else -1.0)
        vv = (1.0 - abs(u)) * (1.0 if v >= 0.0 else -1.0)
        u = uu
        v = vv
    return (u * 0.5 + 0.5) * OCT, (v * 0.5 + 0.5) * OCT


@njit(cache=True)
def oct_dir(k):
    """direction of the centre of texel k"""
    tu = k % OCT
    tv = k // OCT
    u = (tu + 0.5) / OCT * 2.0 - 1.0
    v = (tv + 0.5) / OCT * 2.0 - 1.0
    z = 1.0 - abs(u) - abs(v)
    x = u
    y = v
    if z < 0.0:
        x = (1.0 - abs(v)) * (1.0 if u >= 0.0 else -1.0)
        y = (1.0 - abs(u)) * (1.0 if v >= 0.0 else -1.0)
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


@njit(parallel=True, cache=True)
def vis_moments(ids, nrays, hit_t, spacing):
    """(P, OCT*OCT): mean distance to the nearest surface per direction texel,
    in units of the probe spacing (misses count as 2)."""
    P = hit_t.shape[0]
    K = OCT * OCT
    out = np.zeros((P, K), np.float32)
    maxd = 2.0
    for p in prange(P):
        acc = np.zeros((K, 2))
        for i in range(nrays):
            dx, dy, dz = probe_dir(ids[p], i, nrays)
            d = min(hit_t[p, i] / spacing, maxd)
            for k in range(K):
                cx, cy, cz = oct_dir(k)
                c = cx * dx + cy * dy + cz * dz
                if c <= 0.0:
                    continue
                w = c ** VIS_SHARP
                acc[k, 0] += w * d
                acc[k, 1] += w
        for k in range(K):
            out[p, k] = acc[k, 0] / acc[k, 1] if acc[k, 1] > 0.0 else maxd
    return out


AO_RADIUS = 96.0   # ambient occlusion: surfaces closer than this occlude (game units)


@njit(parallel=True, cache=True)
def probe_ao(ids, nrays, hit_t, radius):
    """Baked ambient occlusion per probe as L1 of the cosine-weighted
    openness: v = min(t / radius, 1) per ray (1 = nothing within radius),
    AO(n) = mean(v) + 2 mean(v w) . n (1 in open space, ~1 on an open floor,
    lower in corners and gaps)."""
    P = hit_t.shape[0]
    out = np.zeros((P, 4), np.float32)
    for p in prange(P):
        s0 = 0.0; sx = 0.0; sy = 0.0; sz = 0.0
        for i in range(nrays):
            dx, dy, dz = probe_dir(ids[p], i, nrays)
            t = hit_t[p, i]
            v = 1.0 if not np.isfinite(t) else min(t / radius, 1.0)
            s0 += v; sx += v * dx; sy += v * dy; sz += v * dz
        out[p, 0] = s0 / nrays
        out[p, 1] = 2.0 * sx / nrays
        out[p, 2] = 2.0 * sy / nrays
        out[p, 3] = 2.0 * sz / nrays
    return out


@njit(cache=True)
def vis_weight(vis, cx, cy, cz, dx, dy, dz, spacing):
    """Visibility of a point at offset (dx,dy,dz) from the probe: soft depth
    test against the 4 nearest direction texels, bilinearly blended."""
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d < 1e-6:
        return 1.0
    fu, fv = oct_uv(dx / d, dy / d, dz / d)
    d = d / spacing
    fu -= 0.5
    fv -= 0.5
    u0 = int(math.floor(fu))
    v0 = int(math.floor(fv))
    au = fu - u0
    av = fv - v0
    acc = 0.0
    for j in range(4):
        tu = min(max(u0 + (j & 1), 0), OCT - 1)
        tv = min(max(v0 + (j >> 1), 0), OCT - 1)
        wb = (au if j & 1 else 1.0 - au) * (av if j >> 1 else 1.0 - av)
        mean = vis[cx, cy, cz, tv * OCT + tu]
        x = min(max((mean + VIS_SOFT - d) / (2.0 * VIS_SOFT), 0.0), 1.0)
        acc += wb * x * x * (3.0 - 2.0 * x)
    return max(acc, 1e-4)


@njit(parallel=True, cache=True)
def classify(probes, nrays, verts, tris, uv, col, tmat, town, mat_tex, mat_flags, mat_thr, atlas,
             bmin, bmax, ba, bb, order):
    """Cheap pre-pass: fraction of rays that see back faces / nothing.
    A probe inside a wall or outside the shell sees mostly back faces."""
    P = probes.shape[0]
    back = np.zeros(P, np.float32)
    miss = np.zeros(P, np.float32)
    for p in prange(P):
        nb = 0
        nm = 0
        for i in range(nrays):
            dx, dy, dz = probe_dir(p, i, nrays)
            t, tri, bu, bv = intersect(probes[p, 0], probes[p, 1], probes[p, 2], dx, dy, dz, 1e7, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, p * 13 + i, town, -1)
            if tri < 0:
                nm += 1
                continue
            i0, i1, i2 = tris[tri, 0], tris[tri, 1], tris[tri, 2]
            e1x = verts[i1, 0] - verts[i0, 0]; e1y = verts[i1, 1] - verts[i0, 1]; e1z = verts[i1, 2] - verts[i0, 2]
            e2x = verts[i2, 0] - verts[i0, 0]; e2y = verts[i2, 1] - verts[i0, 1]; e2z = verts[i2, 2] - verts[i0, 2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            if nx * dx + ny * dy + nz * dz > 0.0 and (mat_flags[tmat[tri]] & 7) == 0:
                nb += 1
        back[p] = nb / nrays
        miss[p] = nm / nrays
    return back, miss


# --------------------------------------------------------------------------
# probe grid lookup (used during bounces and mirrored in the shader)
# --------------------------------------------------------------------------
@njit(cache=True)
def sample_grid(px, py, pz, nx, ny, nz, origin, spacing, dims, coef, valid, vis, out):
    """Trilinear lookup of L1 RGB irradiance with validity and facing weights.
    coef: (X,Y,Z,3,4) [channel][c0,c1x,c1y,c1z]."""
    # normal offset reduces leaking through thin walls
    qx = px + nx * 0.3 * spacing - origin[0]
    qy = py + ny * 0.3 * spacing - origin[1]
    qz = pz + nz * 0.3 * spacing - origin[2]
    fx = qx / spacing; fy = qy / spacing; fz = qz / spacing
    ix = int(math.floor(fx)); iy = int(math.floor(fy)); iz = int(math.floor(fz))
    tx = fx - ix; ty = fy - iy; tz = fz - iz
    acc0 = 0.0; acc1 = 0.0; acc2 = 0.0; wsum = 0.0
    for c in range(8):
        cx = ix + (c & 1); cy = iy + ((c >> 1) & 1); cz = iz + ((c >> 2) & 1)
        if cx < 0 or cy < 0 or cz < 0 or cx >= dims[0] or cy >= dims[1] or cz >= dims[2]:
            continue
        if valid[cx, cy, cz] == 0:
            continue
        w = (tx if c & 1 else 1.0 - tx) * (ty if (c >> 1) & 1 else 1.0 - ty) * (tz if (c >> 2) & 1 else 1.0 - tz)
        # facing weight: probes behind the surface count much less
        dx = origin[0] + cx * spacing - px; dy = origin[1] + cy * spacing - py; dz = origin[2] + cz * spacing - pz
        dl = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
        f = 0.5 * ((dx * nx + dy * ny + dz * nz) / dl + 1.0)
        w *= f * f + 0.02
        # visibility of the (normal-offset) point from the probe
        w *= vis_weight(vis, cx, cy, cz, qx - cx * spacing, qy - cy * spacing, qz - cz * spacing, spacing)
        if w <= 0.0:
            continue
        e0 = coef[cx, cy, cz, 0, 0] + coef[cx, cy, cz, 0, 1] * nx + coef[cx, cy, cz, 0, 2] * ny + coef[cx, cy, cz, 0, 3] * nz
        e1 = coef[cx, cy, cz, 1, 0] + coef[cx, cy, cz, 1, 1] * nx + coef[cx, cy, cz, 1, 2] * ny + coef[cx, cy, cz, 1, 3] * nz
        e2 = coef[cx, cy, cz, 2, 0] + coef[cx, cy, cz, 2, 1] * nx + coef[cx, cy, cz, 2, 2] * ny + coef[cx, cy, cz, 2, 3] * nz
        acc0 += w * max(e0, 0.0); acc1 += w * max(e1, 0.0); acc2 += w * max(e2, 0.0)
        wsum += w
    if wsum > 0.0:
        out[0] = acc0 / wsum; out[1] = acc1 / wsum; out[2] = acc2 / wsum
    else:
        out[0] = 0.0; out[1] = 0.0; out[2] = 0.0


# --------------------------------------------------------------------------
# pass 2: one bounce iteration
# --------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def gather(ids, nrays, hit_pos, hit_nrm, hit_alb, hit_l0, hit_state, origin, spacing, dims, coef, valid, vis):
    P = hit_pos.shape[0]
    out = np.zeros((P, 3, 4), np.float32)
    for p in prange(P):
        e = np.zeros(3)
        s0 = np.zeros(3); sx = np.zeros(3); sy = np.zeros(3); sz = np.zeros(3)
        for i in range(nrays):
            if hit_state[p, i] != 1:
                continue
            dx, dy, dz = probe_dir(ids[p], i, nrays)
            sample_grid(hit_pos[p, i, 0], hit_pos[p, i, 1], hit_pos[p, i, 2],
                        hit_nrm[p, i, 0], hit_nrm[p, i, 1], hit_nrm[p, i, 2],
                        origin, spacing, dims, coef, valid, vis, e)
            for c in range(3):
                L = hit_l0[p, i, c] + hit_alb[p, i, c] * e[c]
                s0[c] += L; sx[c] += L * dx; sy[c] += L * dy; sz[c] += L * dz
        for c in range(3):
            # E(n) = mean(L) + 2 mean(L w) . n   (L1 irradiance of display radiance)
            out[p, c, 0] = s0[c] / nrays
            out[p, c, 1] = 2.0 * sx[c] / nrays
            out[p, c, 2] = 2.0 * sy[c] / nrays
            out[p, c, 3] = 2.0 * sz[c] / nrays
    return out


def dilate_inplace(arr, valid, iterations=4):
    """Fill invalid probes (inside walls) from valid neighbours, in place.
    arr: contiguous (X,Y,Z,...).  Each pass gives the probes next to filled
    ones the mean of their filled neighbours (6 directions, no wrap-around).
    Only those probes are touched, so the memory used is the size of that
    front, not of the grid (a 6x6 cell exterior has 12 million grid points:
    the earlier version made several full copies and ran out of memory).
    Returns the filled mask (X,Y,Z)."""
    X, Y, Z = valid.shape
    flat = arr.reshape(X * Y * Z, -1)
    if not np.shares_memory(flat, arr):
        raise ValueError("dilate_inplace needs a contiguous array")
    filled = valid.astype(bool).ravel()
    dirs = ((Y * Z, 0, 1), (-Y * Z, 0, -1), (Z, 1, 1), (-Z, 1, -1), (1, 2, 1), (-1, 2, -1))
    size = (X, Y, Z)
    for _ in range(iterations):
        f3 = filled.reshape(X, Y, Z)
        nb = np.zeros_like(f3)
        nb[1:] |= f3[:-1]; nb[:-1] |= f3[1:]
        nb[:, 1:] |= f3[:, :-1]; nb[:, :-1] |= f3[:, 1:]
        nb[:, :, 1:] |= f3[:, :, :-1]; nb[:, :, :-1] |= f3[:, :, 1:]
        front = np.nonzero((nb & ~f3).ravel())[0]
        if len(front) == 0:
            break
        coords = np.unravel_index(front, size)
        acc = np.zeros((len(front), flat.shape[1]), flat.dtype)
        cnt = np.zeros(len(front), np.int32)
        for step, axis, sign in dirs:
            c = coords[axis]
            ok = (c + sign >= 0) & (c + sign < size[axis])
            sel = np.nonzero(ok)[0]
            nbi = front[sel] + step
            m = filled[nbi]
            sel, nbi = sel[m], nbi[m]
            acc[sel] += flat[nbi]
            cnt[sel] += 1
        flat[front] = acc / cnt[:, None].astype(flat.dtype)
        filled[front] = True
    return filled.reshape(X, Y, Z)


def dilate(coef, valid, iterations=4):
    """Fill invalid probes (inside walls) from valid neighbours (a copy)."""
    out = np.array(coef, copy=True, order="C")
    dilate_inplace(out, valid, iterations)
    return out


# --------------------------------------------------------------------------
# lamp shadow maps: distance from the lamp to the first surface, per
# direction, octahedral SH_RES x SH_RES.  The shader tests every pixel against
# it, so direct light gets exact shadows (light through doorways, shadows of
# pillars) instead of the probe-interpolated ratio.
# --------------------------------------------------------------------------
SH_RES = 128
SH_MAX = 60000.0  # fits half float


@njit(cache=True)
def oct_dir_res(tu, tv, R):
    u = (tu + 0.5) / R * 2.0 - 1.0
    v = (tv + 0.5) / R * 2.0 - 1.0
    z = 1.0 - abs(u) - abs(v)
    x = u
    y = v
    if z < 0.0:
        x = (1.0 - abs(v)) * (1.0 if u >= 0.0 else -1.0)
        y = (1.0 - abs(u)) * (1.0 if v >= 0.0 else -1.0)
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


@njit(parallel=True, cache=True)
def shadow_maps(lpos, lidx, R, verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                bmin, bmax, ba, bb, order, town):
    n = lidx.shape[0]
    out = np.full((n, R, R), SH_MAX, np.float32)
    for job in prange(n * R):
        s = job // R
        tv = job % R
        li = lidx[s]
        ox, oy, oz = lpos[li, 0], lpos[li, 1], lpos[li, 2]
        for tu in range(R):
            dx, dy, dz = oct_dir_res(tu, tv, R)
            t, tri, bu, bv = intersect(ox, oy, oz, dx, dy, dz, SH_MAX, False,
                                       verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                       bmin, bmax, ba, bb, order, job * 131 + tu, town, li)
            if tri >= 0:
                out[s, tv, tu] = min(t, SH_MAX)
    return out


# --------------------------------------------------------------------------
# deep shadow maps (Lokovic & Veach 2000) of the flames: per direction of a
# lamp's octahedral map, the share of the flame seen from points along it,
# at DEEP_M x the distance of the first surface (1 = that surface itself,
# lit side; beyond = surfaces hidden behind it).  The share is traced: rays
# to DEEP_NS points of the flame's sphere (the lamp's own mesh ignored), so
# penumbrae are exact for any occluders, not estimated per pixel (PCSS).
# Only directions near a depth edge are traced: elsewhere the surface is
# fully lit (1) and what lies behind it fully shadowed (0).
# --------------------------------------------------------------------------
# [0]: the surface itself; [1:]: points behind it at u = 1 - d_surface / d
# = 0.05, 0.4, 0.9 (the angular width of a penumbra grows linearly in u)
DEEP_M = (1.0, 1.0 / 0.95, 1.0 / 0.6, 10.0)
DEEP_NS = 48
DEEP_KMAX = 24     # widest penumbra searched, texels


@njit(cache=True)
def _flame_pt(s, ns, size):
    # stratified point of a sphere of radius size (golden ratio sequences)
    u1 = ((s + 0.5) / ns)
    u2 = (s * 0.6180339887) % 1.0
    u3 = (s * 0.7548776662 + 0.25) % 1.0
    zz = 2.0 * u1 - 1.0
    ph = 6.2831853 * u2
    rr = math.sqrt(max(1.0 - zz * zz, 0.0))
    rad = size * u3 ** (1.0 / 3.0)
    return rr * math.cos(ph) * rad, rr * math.sin(ph) * rad, zz * rad


@njit(parallel=True, cache=True)
def deep_maps(lpos, lidx, lsize, smaps, R, verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
              bmin, bmax, ba, bb, order, town):
    n = lidx.shape[0]
    nm = len(DEEP_M)
    out = np.zeros((n, R, R, nm), np.float32)
    tex = math.pi / R
    for job in prange(n * R):
        s = job // R
        tv = job % R
        li = lidx[s]
        ox, oy, oz = lpos[li, 0], lpos[li, 1], lpos[li, 2]
        size = lsize[li]
        D = smaps[s]
        for tu in range(R):
            d0 = D[tv, tu]
            if d0 >= SH_MAX:
                for j in range(nm):
                    out[s, tv, tu, j] = 1.0
                continue
            # Any depth edge whose penumbra can reach this direction?  Seen
            # from the lamp, an edge at distance De shades directions up to
            # size / De away (the flame's angular radius from the edge), so
            # an edge close to the flame reaches far.
            K = DEEP_KMAX
            edge = False
            for dv in range(-K, K + 1):
                yv = tv + dv
                if yv < 0 or yv >= R:
                    continue
                for du in range(-K, K + 1):
                    xu = tu + du
                    if xu < 0 or xu >= R or du * du + dv * dv > K * K:
                        continue
                    dq = D[yv, xu]
                    if abs(dq - d0) <= 0.1 * d0:
                        continue
                    reach = size / max(min(dq, d0), 1.0) / tex + 2.0
                    if du * du + dv * dv <= reach * reach:
                        edge = True
                        break
                if edge:
                    break
            if not edge:
                out[s, tv, tu, 0] = 1.0
                continue
            dx, dy, dz = oct_dir_res(tu, tv, R)
            for j in range(nm):
                dist = d0 - 1.0 if j == 0 else d0 * DEEP_M[j]
                px = ox + dx * dist; py = oy + dy * dist; pz = oz + dz * dist
                vis = 0
                for k in range(DEEP_NS):
                    fx, fy, fz = _flame_pt(k, DEEP_NS, size)
                    qx = ox + fx - px; qy = oy + fy - py; qz = oz + fz - pz
                    dq = math.sqrt(qx * qx + qy * qy + qz * qz)
                    if dq < 1e-3:
                        vis += 1
                        continue
                    t, tri, bu, bv = intersect(px, py, pz, qx / dq, qy / dq, qz / dq, dq - 0.5, True,
                                               verts, tris, uv, col, tmat, mat_tex, mat_flags, mat_thr, atlas,
                                               bmin, bmax, ba, bb, order, job * 977 + tu * 31 + j * 7 + k, town, li)
                    if tri < 0:
                        vis += 1
                out[s, tv, tu, j] = vis / DEEP_NS
    return out


# --------------------------------------------------------------------------
# lamp reach: per probe the baked lamps whose flame is seen (even partly)
# from somewhere within one grid spacing of it.  The shader skips the other
# lamps at a pixel (other rooms, other floors) without a shadow lookup.
# Governor's Hall: 80% of the lamps shadow-tested per pixel were fully
# hidden there.  Conservative: any of the 5x5x5 points of the box around
# the probe, any of the 3x3 texels of the deep shadow map around its
# direction, more than 0.5% of the flame seen.
# --------------------------------------------------------------------------
REACH_BITS = 11          # integers to 2047 are exact in half floats
REACH_PER_TEX = 4 * REACH_BITS
REACH_MAX_TEX = 3


@njit(cache=True)
def _deep_at(dm, s, tv, tu, m):
    if m <= 1.0:
        return dm[s, tv, tu, 0]
    u = 1.0 - 1.0 / m
    if u <= 0.05:
        return dm[s, tv, tu, 1]
    if u <= 0.4:
        return dm[s, tv, tu, 1] + (dm[s, tv, tu, 2] - dm[s, tv, tu, 1]) * (u - 0.05) / 0.35
    w = min(max((u - 0.4) / 0.5, 0.0), 1.0)
    return dm[s, tv, tu, 2] + (dm[s, tv, tu, 3] - dm[s, tv, tu, 2]) * w


@njit(parallel=True, cache=True)
def reach_fine(lpos, lidx, smaps, dmaps, R, f0, fdims, fstep):
    """visibility of each lamp at the nodes of a grid of step fstep from f0"""
    n = lidx.shape[0]
    FX, FY, FZ = fdims[0], fdims[1], fdims[2]
    out = np.zeros((n, FX, FY, FZ), np.uint8)
    for job in prange(n * FX):
        s = job // FX
        ix = job % FX
        li = lidx[s]
        for iy in range(FY):
            for iz in range(FZ):
                dx = f0[0] + ix * fstep - lpos[li, 0]
                dy = f0[1] + iy * fstep - lpos[li, 1]
                dz = f0[2] + iz * fstep - lpos[li, 2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 1.0:
                    out[s, ix, iy, iz] = 1
                    continue
                a = abs(dx) + abs(dy) + abs(dz)
                ox = dx / a
                oy = dy / a
                if dz < 0.0:
                    nx = (1.0 - abs(oy)) * (1.0 if ox >= 0.0 else -1.0)
                    ny = (1.0 - abs(ox)) * (1.0 if oy >= 0.0 else -1.0)
                    ox = nx
                    oy = ny
                tu0 = min(max(int((ox * 0.5 + 0.5) * R), 0), R - 1)
                tv0 = min(max(int((oy * 0.5 + 0.5) * R), 0), R - 1)
                seen = False
                for dv in range(-1, 2):
                    tv = tv0 + dv
                    if tv < 0 or tv >= R:
                        continue
                    for du in range(-1, 2):
                        tu = tu0 + du
                        if tu < 0 or tu >= R:
                            continue
                        dq = smaps[s, tv, tu]
                        if dq >= SH_MAX or _deep_at(dmaps, s, tv, tu, (dist - 2.0) / max(dq, 1e-3)) > 0.005:
                            seen = True
                            break
                    if seen:
                        break
                if seen:
                    out[s, ix, iy, iz] = 1
    return out


@njit(parallel=True, cache=True)
def _reach_probes(fine, dims):
    n = fine.shape[0]
    X, Y, Z = dims[0], dims[1], dims[2]
    out = np.zeros((X, Y, Z, n), np.uint8)
    for job in prange(X):
        for y in range(Y):
            for z in range(Z):
                for s in range(n):
                    hit = 0
                    for a in range(5):
                        for b in range(5):
                            for c in range(5):
                                if fine[s, 2 * job + a, 2 * y + b, 2 * z + c]:
                                    hit = 1
                                    break
                            if hit:
                                break
                        if hit:
                            break
                    out[job, y, z, s] = hit
    return out


def reach_volumes(origin, spacing, dims, lpos, lidx, smaps, dmaps):
    """[(X,Y,Z,4) float32 volumes]: bit (k % 11) of channel (k // 11) % 4 of
    volume k // 44 = baked lamp (shadow slot) k reaches this probe's box"""
    n = len(lidx)
    if n == 0 or n > REACH_PER_TEX * REACH_MAX_TEX:
        return []
    dims = np.asarray(dims, np.int64)
    fstep = 0.5 * spacing
    f0 = np.asarray(origin, np.float64) - spacing
    fdims = 2 * (dims - 1) + 5
    fine = reach_fine(lpos, lidx, smaps, dmaps, smaps.shape[1], f0, fdims, fstep)
    bits = _reach_probes(fine, dims)
    vols = []
    for t in range((n + REACH_PER_TEX - 1) // REACH_PER_TEX):
        v = np.zeros((*dims, 4), np.float32)
        for k in range(t * REACH_PER_TEX, min(n, (t + 1) * REACH_PER_TEX)):
            r = k - t * REACH_PER_TEX
            v[..., r // REACH_BITS] += bits[..., k].astype(np.float32) * float(1 << (r % REACH_BITS))
        vols.append(v)
    return vols


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def make_grey(sc):
    """Debug bake: every surface plain grey (albedo 0.5 after shade_hit's
    sRGB -> linear), so the probes and their bounces match a grey
    path-traced reference.  Base textures (not glow maps, emission stays)
    to 0.5^(1/2.2), vertex colours and material scales to 1; alpha kept
    (alpha-tested leaves keep their holes)."""
    base = set(int(t) for t in sc["mat_tex"] if t >= 0)
    glow = set(int(t) for t in sc["mat_glow"] if t >= 0)
    g = 0.5 ** (1.0 / 2.2)
    for t in base - glow:
        sc["atlas"][t, :, :, :3] = g
    sc["acol"][:, :3] = 1.0
    sc["mat_kalb"][:] = 1.0


SHARE_N = 4        # lamps per probe whose share of the bounced light is stored
SHARE_Q = 15.0     # share quantised to 1/15 (4 bits)


def pack_share(share):
    """per probe the SHARE_N lamps (shadow slots) with the largest share of
    the light bounced to it, as one float16-exact number each:
    (slot + 1) * 16 + round(share * 15); 0 = none.  Slots above 126 are not
    stored (their removal does not change the bounce)."""
    P = share.shape[0]
    ns = share.shape[1] - 1
    out = np.zeros((P, SHARE_N), np.float32)
    if ns == 0:
        return out
    tot = np.maximum(share[:, ns], 1e-30)
    frac = share[:, :ns] / tot[:, None]
    order = np.argsort(-frac, axis=1)[:, :SHARE_N]
    for j in range(order.shape[1]):
        s = order[:, j]
        f = frac[np.arange(P), s]
        q = np.round(f * SHARE_Q)
        ok = (q > 0) & (s < 127)
        out[:, j] = np.where(ok, (s + 1) * 16.0 + q, 0.0)
    return out


def bake(sc, spacing=64.0, nrays=192, bounces=4, cutoff=2e-4, margin=0.25, albedo_scale=1.0, log=print):
    v = sc["verts"]
    lo = v.min(0) + spacing * margin
    hi = v.max(0) - spacing * margin
    dims = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 2)
    origin = lo - ((dims - 1) * spacing - (hi - lo)) * 0.5
    gx, gy, gz = np.meshgrid(*(origin[k] + np.arange(dims[k]) * spacing for k in range(3)), indexing="ij")
    probes = np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float64)
    log(f"  grid {tuple(dims)} = {len(probes)} probes, spacing {spacing}, {nrays} rays")

    lpos, linten, lum = sc["light_pos"], sc["light_int"], sc["light_lum"]
    pp, ecol, ek, erad = sc["light_pp"], sc["light_ecol"], sc["light_ek"], sc["light_erad"]
    geo = (sc["verts"], sc["tris"], sc["uv"], sc["col"])
    import time
    t0 = time.time()
    # 1) classify every grid point with a few rays
    backfrac, missfrac = classify(probes, 32, sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"], sc["town"],
                                  sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                                  sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"])
    # inside a wall: sees back faces.  Rays that escape through gaps in the
    # (often unclosed) interior shell are fine; only probes that see almost
    # nothing at all (far outside the building) are dropped.
    valid_flat = (backfrac < 0.15) & (missfrac < 0.9)
    valid = valid_flat.reshape(tuple(dims)).astype(np.uint8)
    ids = np.nonzero(valid_flat)[0].astype(np.int64)
    log(f"  valid probes: {len(ids)} / {valid.size} (classified in {time.time() - t0:.1f}s)")

    # lamps with a shadow map = the shader's baked lamps (index = slot)
    lidx = np.array([i for i, L in enumerate(sc["lights"])
                     if pp[i] == 1 and L.get("phys_intensity") is None], np.int64)
    slot_of = np.full(len(lpos), -1, np.int64)
    slot_of[lidx] = np.arange(len(lidx))

    # 2) full tracing only for valid probes
    t0 = time.time()
    hp, hn, ha, hl, hs, ht, _bf, dsh, dun, dext, leng, share, hw = trace_probes(
        probes[ids], ids, nrays, lpos, linten, lum, cutoff, pp, ecol, ek, erad,
        sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["emis"], sc["tmat"], sc["town"],
        sc["mat_tex"], sc["mat_glow"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
        sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"], sc["acol"], sc["mat_kalb"] * float(albedo_scale),
        slot_of, len(lidx))
    log(f"  traced in {time.time() - t0:.1f}s")
    vflat = vis_moments(ids, nrays, ht, float(spacing))

    def scatter(a, shape):
        full = np.zeros((valid.size,) + shape, np.float32)
        full[ids] = a.reshape((len(ids),) + shape)
        return full.reshape(tuple(dims) + shape)

    vis = scatter(vflat, (OCT * OCT,))
    coef = np.zeros((*dims, 3, 4), np.float32)
    for b in range(bounces):
        t0 = time.time()
        flat = gather(ids, nrays, hp, hn, ha, hl, hs, origin, float(spacing), dims, coef, valid, vis)
        coef = dilate(scatter(flat, (3, 4)), valid)
        log(f"  bounce {b + 1}: mean E_ind {coef[valid > 0][..., 0].mean():.4f} ({time.time() - t0:.1f}s)")

    # window light: the same gathering with the sky seen through the glass
    # as the only source (its bounces off the room included); the glass
    # itself reflects nothing of it
    win = None
    nwin = int((hw > 0).sum())
    if nwin:
        t0 = time.time()
        haw = ha.copy()
        haw[hw > 0] = 0.0
        hlw = np.repeat(hw[..., None], 3, axis=-1).astype(np.float32)
        win = np.zeros((*dims, 3, 4), np.float32)
        for b in range(bounces):
            flat = gather(ids, nrays, hp, hn, haw, hlw, hs, origin, float(spacing), dims, win, valid, vis)
            win = dilate(scatter(flat, (3, 4)), valid)
        log(f"  window light: {nwin} rays through window glass, mean E {win[valid > 0][..., 0].mean():.4f}"
            f" ({time.time() - t0:.1f}s)")

    shadow = dilate(scatter(np.stack([dsh, dun], 1), (2, 4)), valid)
    # what the shader adds on top of per-pixel direct light: all bounces plus
    # the direct light of lamps it cannot see (those are not in coef, so the
    # bounce iterations above did not count them twice)
    eout = dilate(coef + scatter(dext, (3, 4)), valid)
    leng = dilate(scatter(leng, (3, 4)), valid)
    hidden = int((pp == 0).sum())
    log(f"  lights: {len(pp)} total, {hidden} not visible to post shaders (empty/negative)")
    # shadow maps for lamps the shader sees
    t0 = time.time()
    smaps = shadow_maps(lpos, lidx, SH_RES, sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"],
                        sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                        sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"], sc["town"]) \
        if len(lidx) else np.zeros((0, SH_RES, SH_RES), np.float32)
    log(f"  {len(lidx)} lamp shadow maps ({time.time() - t0:.1f}s)")
    t0 = time.time()
    lsize = np.array([max(float(L.get("size") or 4.0), 0.5) for L in sc["lights"]], np.float64)
    dmaps = deep_maps(lpos, lidx, lsize, smaps, SH_RES, sc["verts"], sc["tris"], sc["uv"], sc["col"], sc["tmat"],
                      sc["mat_tex"], sc["mat_flags"], sc["mat_thr"], sc["atlas"],
                      sc["bmin"], sc["bmax"], sc["ba"], sc["bb"], sc["order"], sc["town"]) \
        if len(lidx) else np.zeros((0, SH_RES, SH_RES, len(DEEP_M)), np.float32)
    log(f"  deep shadow maps of the flames ({time.time() - t0:.1f}s)")
    t0 = time.time()
    reach = reach_volumes(origin, float(spacing), dims, lpos, lidx, smaps, dmaps)
    if len(reach):
        log(f"  lamp reach per probe ({time.time() - t0:.1f}s)")
    # probes that got data by dilation (inside walls next to valid ones):
    # used by the shader only where no valid probe is around
    filled = valid.astype(bool)
    for _ in range(4):
        f = filled.copy()
        f[1:] |= filled[:-1]; f[:-1] |= filled[1:]
        f[:, 1:] |= filled[:, :-1]; f[:, :-1] |= filled[:, 1:]
        f[:, :, 1:] |= filled[:, :, :-1]; f[:, :, :-1] |= filled[:, :, 1:]
        filled = f
    return dict(origin=origin, spacing=float(spacing), dims=dims, eind=eout, ebounce=coef, filled=filled,
                share=scatter(pack_share(share), (4,)),
                ao=dilate(scatter(probe_ao(ids, nrays, ht, AO_RADIUS), (4,)), valid),
                shadow_maps=smaps, deep_maps=dmaps, shadow_lights=lidx,
                **{f"reach{j}": v for j, v in enumerate(reach)},
                **({f"win{c}": win[..., c, :] for c in range(3)} if win is not None else {}),
                shadow=shadow, leng=leng, valid=valid, vis=vis)
