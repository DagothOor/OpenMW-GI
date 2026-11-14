"""Far sun shadows: the horizon maps of the baked exterior regions, cut into
one-cell pieces, read around the player.

The shader of an exterior region holds the horizon map of its own block
only, and only one exterior shader runs (the one of the block the player
stands in), so a baked block seen from outside had no baked shadows.  Here
every baked block's horizon map is cut into cells (8192 units), each piece
with one extra brick row on the +x and +y sides so that it can be read
without its neighbours.  For every cell that has data in its 3x3
neighbourhood a variant of the region's (or the open sky) shader is
written, igi_extc_<x>_<y>: the same shader plus a pass "igifar" that
reads the pieces of those 9 cells and gives, beyond the engine's shadow
map, the signed distance to the baked shadow edge for the pixels outside
the shader's own block.  player.lua takes the variant of the cell the
player stands in (scripts/interiorgi/extcells.lua).

A pass binds every texture of its technique, and a fragment program can
use about 32: the pieces are read in a pass of their own (2 textures per
cell, 18 at most) and handed to the main pass in a render target.
Changing cells switches shaders, which loads the textures of the new
cells: the price is a pause at the cell border (to be measured).

Usage: from rebuild_shaders.py and bake_exteriors.py, build(out_dir).
"""
import json
import math
import os
import re
import struct

import numpy as np

CELL = 8192.0
BR = 4


def read_dds_volume_rgba8(path):
    """the inverse of writer.write_dds_volume_rgba8: (Z, Y, X, 4) RGBA"""
    with open(path, "rb") as f:
        data = f.read()
    Y, X = struct.unpack_from("<II", data, 12)
    Z = struct.unpack_from("<I", data, 24)[0]
    vol = np.frombuffer(data, np.uint8, count=Z * Y * X * 4, offset=128).reshape(Z, Y, X, 4)
    return vol[..., [2, 1, 0, 3]]


def _vec3(s):
    s = s[s.index("(") + 1:] if "(" in s else s
    return np.array([float(v) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?", s)[:3]])


def region_horizon(text, out_dir):
    """horizon constants and volumes (X, Y, Z, 4) of a built region shader, or None"""
    m = re.search(r"#define IGI_HORIZON (\d+)", text)
    if not m or m.group(1) == "0":
        return None
    g = lambda pat: re.search(pat, text).group(1)  # noqa: E731
    fmt = re.search(r"#define IGI_HOR_SDF (\d+)", text)
    srcs = dict(re.findall(r'sampler_3d (igiHInd|igiHor) \{\s*source = "([^"]+)"', text))
    if "igiHInd" not in srcs or "igiHor" not in srcs:
        return None
    if not all(os.path.exists(os.path.join(out_dir, p)) for p in srcs.values()):
        return None
    ind = read_dds_volume_rgba8(os.path.join(out_dir, srcs["igiHInd"]))
    atl = read_dds_volume_rgba8(os.path.join(out_dir, srcs["igiHor"]))
    return dict(origin=_vec3(g(r"const vec3 HOR_ORIGIN = (.*?);")),
                spacing=float(g(r"const float HOR_SPACING = (.*?);")),
                dims=_vec3(g(r"const vec3 HOR_DIMS = (.*?);")).astype(int),
                fmt=int(fmt.group(1)) if fmt else 0,
                match_sun=g(r"const bool MATCH_SUN = (\w+);") == "true",
                ind=np.transpose(ind, (2, 1, 0, 3)), atl=np.transpose(atl, (2, 1, 0, 3)),
                srcs=[os.path.join(out_dir, srcs["igiHInd"]), os.path.join(out_dir, srcs["igiHor"])])


def cut_cell(R, cx, cy):
    """the piece of region R covering cell (cx, cy) with one extra brick row
    on +x and +y: (index (X, Y, Z, 4), atlas (X, Y, Z, 4), constants) or None"""
    h = R["spacing"]
    nb = int(round(CELL / (BR * h)))
    pages = 4 if R["fmt"] in (1, 2) else 1
    ox, oy = R["origin"][0], R["origin"][1]
    bx0 = int(round((cx * CELL - ox) / (BR * h)))
    by0 = int(round((cy * CELL - oy) / (BR * h)))
    ind = R["ind"]
    BX, BY, BZ = ind.shape[:3]
    xs = range(max(bx0, 0), min(bx0 + nb + 1, BX))
    ys = range(max(by0, 0), min(by0 + nb + 1, BY))
    if not len(xs) or not len(ys):
        return None
    sub = ind[xs.start:xs.stop, ys.start:ys.stop]
    keys = np.argwhere(sub[..., 3] == 255)
    if not len(keys):
        return None
    n = len(keys)
    ax = int(math.ceil(n ** (1.0 / 3.0))); ay = ax; az = int(math.ceil(n / (ax * ay)))
    cbd = (nb + 1, nb + 1, BZ)
    cind = np.zeros(cbd + (4,), np.uint8)
    catl = np.zeros((ax * BR * pages, ay * BR, az * BR, 4), np.uint8)
    for i, (kx, ky, kz) in enumerate(keys):
        sx, sy, sz = (int(v) for v in sub[kx, ky, kz, :3])
        tx, ty, tz = i % ax, (i // ax) % ay, i // (ax * ay)
        catl[tx * BR * pages:(tx + 1) * BR * pages, ty * BR:(ty + 1) * BR, tz * BR:(tz + 1) * BR] = \
            R["atl"][sx * BR * pages:(sx + 1) * BR * pages, sy * BR:(sy + 1) * BR, sz * BR:(sz + 1) * BR]
        cx_, cy_ = kx + (xs.start - bx0), ky + (ys.start - by0)
        cind[cx_, cy_, kz] = (tx, ty, tz, 255)
    const = dict(origin=[cx * CELL, cy * CELL, float(R["origin"][2])], spacing=h,
                 dims=[(nb + 1) * BR, (nb + 1) * BR, int(R["dims"][2])], bdims=list(cbd),
                 adims=[ax * BR * pages, ay * BR, az * BR], fmt=R["fmt"])
    return cind, catl, const


def _cname(cx, cy):
    f = lambda v: ("m%d" % -v) if v < 0 else str(v)  # noqa: E731
    return f"{f(cx)}_{f(cy)}"


FAR_PASS = r"""fragment igifar(target=@CMRT@_far) {
    // Far baked sun shadows from the one-cell pieces of the horizon maps
    // (far.py): r = signed distance to the shadow edge (game units, + lit),
    // g = least penumbra half width the data allows, b = 1 where found,
    // a = widest penumbra half width the data holds.  Only beyond 3/4 of
    // the engine's shadow distance.
    omw_In vec2 omw_TexCoord;
    const int FN = @FN@;
    const vec4 FC_ORG[FN] = vec4[FN](@FORG@);    // origin xyz, spacing
    const vec4 FC_DIM[FN] = vec4[FN](@FDIM@);    // points xyz, format (0 bits, 1/2 distance, 3 moments)
    const vec4 FC_BD[FN] = vec4[FN](@FBD@);      // bricks xyz
    const vec4 FC_AD[FN] = vec4[FN](@FAD@);      // atlas xyz
    const float FHBR = 4.0;
    const float FSDF_MAX = 1.5;
    const bool FMATCH = @FMATCH@;   // [Shaders] match sunlight to sun at bake time

    vec4 fInd(int c, vec3 t)
    {
@FIND@
        return vec4(0.0);
    }

    vec4 fHor(int c, vec3 t)
    {
@FHOR@
        return vec4(0.0);
    }

    float fBit(vec4 v, float k)
    {
        float c = k < 8.0 ? v.r : (k < 16.0 ? v.g : (k < 24.0 ? v.b : v.a - 128.0));
        float b = k - 8.0 * min(floor(k / 8.0), 3.0);
        return mod(floor(c / exp2(b) + 0.001), 2.0);
    }

    float fNib(vec4 t, float j)
    {
        float c = floor(j / 2.0);
        float byte = c < 0.5 ? t.r : (c < 1.5 ? t.g : (c < 2.5 ? t.b : t.a));
        return mod(j, 2.0) < 0.5 ? mod(byte, 16.0) : floor(byte / 16.0);
    }

    void main()
    {
        omw_FragColor = vec4(0.0);
        vec2 uv = omw_TexCoord;
        if (omw_GetDepth(uv) >= 0.999999)
            return;
        vec3 P = omw_GetWorldPosFromUV(uv);
        if (length(P - omw.eyePos.xyz) < 0.75 * uShadowDistance)
            return;
        vec3 Nraw = omw_GetNormalsWorldSpace(uv);
        if (dot(Nraw, Nraw) < 0.0025)
            return;
        vec3 N = normalize(Nraw);
        int c = -1;
        vec2 cell = floor(P.xy / 8192.0) * 8192.0;
        for (int i = 0; i < FN; ++i)
        {
            if (all(lessThan(abs(FC_ORG[i].xy - cell), vec2(1.0))))
                c = i;
        }
        if (c < 0)
            return;
        vec3 org = FC_ORG[c].xyz;
        float h = FC_ORG[c].w;
        vec3 dims = FC_DIM[c].xyz;
        float fmt = FC_DIM[c].w;
        vec3 bd = FC_BD[c].xyz;
        vec3 ad = FC_AD[c].xyz;
        vec3 l = -normalize(omw.sunVec.xyz);
        float orbit = clamp(-0.1875 * l.x / min(l.y, -1e-4), -1.0, 1.0);
        float ks = clamp(orbit * 0.5 + 0.5, 0.0, 1.0) * 30.0;
        float k0 = min(floor(ks), 29.0);
        float kf = clamp(ks - k0, 0.0, 1.0);
        vec3 Q = P;   // distance and moment formats: read at the surface point
        if (fmt < 0.5)
        {
            // bits: read off the surface, towards the sun (as horizonDist)
            vec3 sdir = normalize(vec3(400.0 * orbit, -75.0, FMATCH ? 400.0 - abs(400.0 * orbit) : 100.0));
            float csd = dot(N, sdir);
            Q = P + N * (0.5 * h);
            if (csd > 0.0)
            {
                float ts = min(0.5 * h / csd, h);
                Q = P + sdir * ts + N * max(0.5 * h - ts * csd, 0.0);
            }
        }
        vec3 q = (Q - org) / h;
        vec3 b0 = floor(q);
        vec3 f = q - b0;
        float sum0 = 0.0, sum1 = 0.0, wsum = 0.0, thin = 0.0;
        vec3 g0 = vec3(0.0), g1 = vec3(0.0);
        for (int k = 0; k < 8; ++k)
        {
            vec3 o = vec3(float(k - (k / 2) * 2), float(k / 2 - (k / 4) * 2), float(k / 4));
            vec3 g = b0 + o;
            if (any(lessThan(g, vec3(0.0))) || any(greaterThanEqual(g, dims)))
                continue;
            vec3 w3 = mix(1.0 - f, f, o);
            float nw = fmt < 0.5 ? clamp(dot(org + g * h - P, N) / h + 0.25, 0.0, 1.0) : 1.0;
            bool momf = fmt > 2.5;
            float w = w3.x * w3.y * w3.z * nw;
            if (w <= 0.0)
                continue;
            vec3 br = floor(g / FHBR);
            vec4 ind = fInd(c, (br + 0.5) / bd);
            if (ind.w < 0.5)
                continue;
            vec3 a = floor(ind.xyz * 255.0 + 0.5) * FHBR + (g - br * FHBR);
            float s0, s1;
            if (momf)
            {
                // moments: signed time to the nearest moment (horTau in the main pass)
                vec4 v = floor(fHor(c, (a + 0.5) / ad) * 255.0 + 0.5);
                if (dot(v, vec4(1.0)) < 0.5)
                    continue;
                float tau = 2.0, lit = 0.0;
                for (int i = 0; i < 4; ++i)
                {
                    float b = i == 0 ? v.r : (i == 1 ? v.g : (i == 2 ? v.b : v.a));
                    if (b > 254.5)
                        continue;
                    float m = b / 255.0 * 2.0 - 1.0;
                    if (m <= orbit)
                        lit = 1.0 - lit;
                    tau = min(tau, abs(orbit - m));
                }
                s0 = lit > 0.5 ? tau : -tau;
                s1 = s0;
                vec3 dg = vec3((o.x * 2.0 - 1.0) * w3.y * w3.z, (o.y * 2.0 - 1.0) * w3.x * w3.z,
                               (o.z * 2.0 - 1.0) * w3.x * w3.y);
                g0 += dg * s0;
            }
            else if (fmt < 0.5)
            {
                vec4 v = floor(fHor(c, (a + 0.5) / ad) * 255.0 + 0.5);
                if (v.a < 128.0)
                    continue;
                s0 = fBit(v, k0);
                s1 = fBit(v, k0 + 1.0);
                vec3 dg = vec3((o.x * 2.0 - 1.0) * w3.y * w3.z, (o.y * 2.0 - 1.0) * w3.x * w3.z,
                               (o.z * 2.0 - 1.0) * w3.x * w3.y) * nw;
                g0 += dg * s0;
                g1 += dg * s1;
            }
            else
            {
                float p0 = floor(k0 / 8.0);
                float j = k0 - 8.0 * p0;
                vec4 t0 = floor(fHor(c, (vec3(a.x * 4.0 + p0, a.y, a.z) + 0.5) / ad) * 255.0 + 0.5);
                float q0 = fNib(t0, j);
                float q1 = j < 6.5 ? fNib(t0, j + 1.0)
                                   : fNib(floor(fHor(c, (vec3(a.x * 4.0 + p0 + 1.0, a.y, a.z) + 0.5) / ad) * 255.0 + 0.5), 0.0);
                if (q0 < 0.5 || q1 < 0.5)
                    continue;
                s0 = (q0 - 8.0) / 7.0 * FSDF_MAX;
                s1 = (q1 - 8.0) / 7.0 * FSDF_MAX;
                if (fmt > 1.5)
                    thin += w * fNib(floor(fHor(c, (vec3(a.x * 4.0 + 3.0, a.y, a.z) + 0.5) / ad) * 255.0 + 0.5), 7.0) / 15.0;
            }
            sum0 += w * s0;
            sum1 += w * s1;
            wsum += w;
        }
        if (wsum < 1e-4)
            return;
        float inv = 1.0 / wsum;
        float d;
        float wmax;
        if (fmt > 2.5)
        {
            float slope = length(g0 * inv) / h;
            float tau = sum0 * inv;
            d = slope > 1e-7 ? tau / slope : (tau > 0.0 ? 1e4 : -1e4);
            wmax = 1e4;
            thin = 0.0;
        }
        else if (fmt < 0.5)
        {
            // value and slope of the bit field -> distance to the 0.5 line
            float lim = 4.0 * h;
            float v0 = sum0 * inv, v1 = sum1 * inv;
            float l0 = length(g0 * inv / h), l1 = length(g1 * inv / h);
            float d0 = l0 > 1e-5 ? clamp((v0 - 0.5) / l0, -lim, lim) : (v0 > 0.5 ? lim : -lim);
            float d1 = l1 > 1e-5 ? clamp((v1 - 0.5) / l1, -lim, lim) : (v1 > 0.5 ? lim : -lim);
            d = mix(d0, d1, kf);
            wmax = 4.0 * h;
            thin = 0.25;   // no averaging here: the grid steps need some width
        }
        else
        {
            d = mix(sum0, sum1, kf) * inv * h;
            wmax = 0.9 * FSDF_MAX * h;
            thin *= inv;
        }
        omw_FragColor = vec4(d, thin * 0.75 * h, 1.0, wmax);
    }
}

"""

FAR_RT = """render_target @CMRT@_far {
    width_ratio = 1.0;
    height_ratio = 1.0;
    internal_format = rgba16f;
    source_type = float;
    source_format = rgba;
    min_filter = nearest;
    mag_filter = nearest;
    clear_color = vec4(0.0, 0.0, 0.0, 0.0);
}

"""


def variant(base, cells):
    """base shader text + the far pass over the given pieces [(name, const)]"""
    m = re.search(r"fragment main\(target=(\w+)_fin, rt1=(\w+), rt2=(\w+)_gi(, rt3=\w+_zp)?\)", base)
    if not m:
        raise ValueError("far: main pass of the base shader not found")
    cm = m.group(1)
    # the far target after the existing ones (rt3 = half resolution depth
    # since 14.11: the screen GI is upsampled with it)
    if m.group(4):
        t = base.replace(m.group(0), f"fragment main(target={cm}_fin, rt1={m.group(2)}, rt2={cm}_gi, rt3={cm}_zp, rt4={cm}_far)")
    else:
        t = base.replace(m.group(0), f"fragment main(target={cm}_fin, rt1={m.group(2)}, rt2={cm}_gi, rt3={cm}_far)")
    t = t.replace("#define IGI_FAR 0", "#define IGI_FAR 1")
    t = re.sub(r"passes = (.*?), main, out;", r"passes = \1, igifar, main, out;", t)
    smp = []
    for i, (nm, _) in enumerate(cells):
        for kind, suf in (("Ind", "hind"), ("Hor", "hor")):
            smp.append(f"sampler_3d igiF{i}{kind} {{\n    source = \"textures/interiorgi/igi_far_{nm}_{suf}.dds\";\n"
                       f"    min_filter = nearest;\n    mag_filter = nearest;\n    wrap_s = clamp_to_edge;\n"
                       f"    wrap_t = clamp_to_edge;\n    wrap_r = clamp_to_edge;\n}}\n")
    v4 = lambda a, w: f"vec4({a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f}, {w:.2f})"  # noqa: E731
    mm = re.search(r"const bool MATCH_SUN = (\w+);", base)
    fp = FAR_PASS.replace("@FN@", str(len(cells))).replace("@FMATCH@", mm.group(1) if mm else "true")
    fp = fp.replace("@FORG@", ", ".join(v4(c["origin"], c["spacing"]) for _, c in cells))
    fp = fp.replace("@FDIM@", ", ".join(v4(c["dims"], c["fmt"]) for _, c in cells))
    fp = fp.replace("@FBD@", ", ".join(v4(c["bdims"], 0) for _, c in cells))
    fp = fp.replace("@FAD@", ", ".join(v4(c["adims"], 0) for _, c in cells))
    fp = fp.replace("@FIND@", "\n".join(f"        if (c == {i}) return omw_Texture3D(igiF{i}Ind, t);" for i in range(len(cells))))
    fp = fp.replace("@FHOR@", "\n".join(f"        if (c == {i}) return omw_Texture3D(igiF{i}Hor, t);" for i in range(len(cells))))
    fp = fp.replace("@CMRT@", cm)
    i = t.index("fragment main(")
    t = t[:i] + FAR_RT.replace("@CMRT@", cm) + fp + t[i:]
    # samplers go with the others at the top
    j = t.index("sampler_")
    return t[:j] + "\n".join(smp) + "\n" + t[j:]


def build(out_dir, log=print):
    """cut all registered regions into cells, write the pieces, the shader
    variants and scripts/interiorgi/extcells.lua"""
    reg_path = os.path.join(out_dir, "exteriors.json")
    sh_dir = os.path.join(out_dir, "shaders")
    tex_dir = os.path.join(out_dir, "textures", "interiorgi")
    reg = {}
    if os.path.exists(reg_path):
        with open(reg_path, encoding="utf-8") as f:
            reg = json.load(f)
    import writer
    pieces = {}      # (cx, cy) -> const
    owner = {}       # (cx, cy) -> region shader (first in the registry wins)
    for e in reg.values():
        path = os.path.join(sh_dir, e["shader"] + ".omwfx")
        if not os.path.exists(path):
            continue
        x0, y0, x1, y1 = e["bounds"]
        cells = [(cx, cy) for cx in range(int(math.floor(x0 / CELL)), int(math.ceil(x1 / CELL)))
                 for cy in range(int(math.floor(y0 / CELL)), int(math.ceil(y1 / CELL)))]
        for c in cells:
            owner.setdefault(c, e["shader"])
        todo = [c for c in cells if c not in pieces]
        if not todo:
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        R = None
        for c in todo:
            nm = _cname(*c)
            ip = os.path.join(tex_dir, f"igi_far_{nm}_hind.dds")
            ap = os.path.join(tex_dir, f"igi_far_{nm}_hor.dds")
            meta = os.path.join(tex_dir, f"igi_far_{nm}.json")
            src_m = os.path.getmtime(path)
            for p in re.findall(r'source = "(textures/interiorgi/[^"]*_h(?:ind|or)\.dds)"', text):
                if os.path.exists(os.path.join(out_dir, p)):
                    src_m = max(src_m, os.path.getmtime(os.path.join(out_dir, p)))
            if os.path.exists(meta) and os.path.exists(ip) and os.path.exists(ap) and os.path.getmtime(meta) >= src_m:
                with open(meta, encoding="utf-8") as f:
                    m = json.load(f)
                if m.get("region") == e["shader"]:
                    pieces[c] = m["const"]
                    continue
            if R is None:
                R = region_horizon(text, out_dir)
                if R is None:
                    break
            got = cut_cell(R, *c)
            if got is None:
                continue
            cind, catl, const = got
            tr = lambda v: np.ascontiguousarray(np.transpose(v, (2, 1, 0, 3)))  # noqa: E731
            writer.write_dds_volume_rgba8(ip, tr(cind))
            writer.write_dds_volume_rgba8(ap, tr(catl))
            with open(meta, "w", encoding="utf-8") as f:
                json.dump(dict(region=e["shader"], const=const), f)
            pieces[c] = const
    # variants: every cell with a piece in its 3x3 neighbourhood
    targets = {(cx + dx, cy + dy) for (cx, cy) in pieces for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    base_cache = {}
    lines = ["-- generated by far.py: exterior cell \"x,y\" -> shader with the far shadows of its 3x3 cells",
             "return {"]
    for (cx, cy) in sorted(targets):
        near = [((cx + dx, cy + dy), pieces[(cx + dx, cy + dy)]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if (cx + dx, cy + dy) in pieces]
        base_name = owner.get((cx, cy), writer.EXT_DEFAULT)
        if base_name not in base_cache:
            bp = os.path.join(sh_dir, base_name + ".omwfx")
            if not os.path.exists(bp):
                continue
            with open(bp, encoding="utf-8") as f:
                base_cache[base_name] = f.read()
        if "#define IGI_FAR 0" not in base_cache[base_name]:
            continue   # built before the far shadows: rebuild the shaders first
        name = f"igi_extc_{_cname(cx, cy)}"
        text = variant(base_cache[base_name], [(_cname(*c), k) for c, k in near])
        text = re.sub(r'description = "(.*?)";', lambda mm: f'description = "{mm.group(1)} (far shadows, cell {cx},{cy})";', text, count=1)
        with open(os.path.join(sh_dir, name + ".omwfx"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        lines.append(f'    ["{cx},{cy}"] = "{name}",')
    lines.append("}")
    sdir = os.path.join(out_dir, "scripts", "interiorgi")
    os.makedirs(sdir, exist_ok=True)
    with open(os.path.join(sdir, "extcells.lua"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    log(f"far shadows: {len(pieces)} cells with horizon data, {len(lines) - 3} cell shaders")
