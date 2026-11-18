"""Write the mod folder:

  <out>/textures/interiorgi/<cell>_<k>.dds   3D RGBA16F probe volumes
  <out>/shaders/<shader>.omwfx                one post shader per cell
  <out>/scripts/interiorgi/player.lua         switches shaders on cell change
  <out>/scripts/interiorgi/cells.lua          cell name -> shader name
  <out>/InteriorGI.omwscripts
  <out>/InteriorGI.esp                         interior sunlight set to 0

Texture layout (x, y, z = probe index, texel centres):
  0..2  E_ind R, G, B      (c0, c1x, c1y, c1z) bounces + hidden-light direct
  3     D_sh               shadowed direct of shader-visible lights (luminance)
  4     D_un               same unshadowed; c0 is negative for invalid probes
  5..7  L_ext R, G, B      engine lighting of lights the shader cannot see
"""
import glob
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# DDS (legacy header, D3DFMT_A16B16G16R16F = 113, volume texture)
# --------------------------------------------------------------------------
def write_dds_volume_rgba16f(path, vol):
    """vol: float array (Z, Y, X, 4)."""
    Z, Y, X, C = vol.shape
    assert C == 4
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x800000  # caps|height|width|pixfmt|pitch|depth
    header = struct.pack(
        "<4sIIIIIII11I",
        b"DDS ", 124, DDSD, Y, X, X * 8, Z, 1, *([0] * 11))
    pixfmt = struct.pack("<IIIIIIII", 32, 0x4, 113, 0, 0, 0, 0, 0)
    caps = struct.pack("<IIIII", 0x1000 | 0x8, 0x200000, 0, 0, 0)
    data = np.ascontiguousarray(vol.astype(np.float16)).tobytes()
    with open(path, "wb") as f:
        f.write(header + pixfmt + caps + data)


def write_dds_volume_rgba8(path, vol):
    """vol: uint8 array (Z, Y, X, 4) RGBA, written as A8R8G8B8 (uncompressed)."""
    Z, Y, X, C = vol.shape
    assert C == 4
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x800000
    header = struct.pack("<4sIIIIIII11I", b"DDS ", 124, DDSD, Y, X, X * 4, Z, 1, *([0] * 11))
    pixfmt = struct.pack("<IIIIIIII", 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    caps = struct.pack("<IIIII", 0x1000 | 0x8, 0x200000, 0, 0, 0)
    bgra = np.ascontiguousarray(vol[..., [2, 1, 0, 3]].astype(np.uint8))
    with open(path, "wb") as f:
        f.write(header + pixfmt + caps + bgra.tobytes())


BRICK = 4  # probes per brick edge


def write_dds_2d_rgba16f(path, img):
    """img: float array (H, W, 4)."""
    H, W, C = img.shape
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8
    header = struct.pack("<4sIIIIIII11I", b"DDS ", 124, DDSD, H, W, W * 8, 0, 1, *([0] * 11))
    pixfmt = struct.pack("<IIIIIIII", 32, 0x4, 113, 0, 0, 0, 0, 0)
    caps = struct.pack("<IIIII", 0x1000, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(header + pixfmt + caps + np.ascontiguousarray(img.astype(np.float16)).tobytes())


def write_dds_2d_rgba8(path, img):
    """img: uint8 array (H, W, 4) RGBA, written as A8R8G8B8 (uncompressed)."""
    H, W, C = img.shape
    assert C == 4
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8
    header = struct.pack("<4sIIIIIII11I", b"DDS ", 124, DDSD, H, W, W * 4, 0, 1, *([0] * 11))
    pixfmt = struct.pack("<IIIIIIII", 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    caps = struct.pack("<IIIII", 0x1000, 0, 0, 0, 0)
    bgra = np.ascontiguousarray(img[..., [2, 1, 0, 3]].astype(np.uint8))
    with open(path, "wb") as f:
        f.write(header + pixfmt + caps + bgra.tobytes())


def pack_deep_maps(maps, cols):
    """(n, R, R, 4) flame visibility at the 4 depths (baker.deep_maps) ->
    RGBA8 atlas, one lamp per tile, cols tiles per row (as the depth atlas,
    whose tile i holds lamps 4i..4i+3: deep tile of lamp s = s)."""
    n = maps.shape[0]
    R = maps.shape[1] if n else 1
    cols = max(min(n, 16), 1)
    rows = max((n + cols - 1) // cols, 1)
    img = np.full((rows * R, cols * R, 4), 255, np.uint8)
    for s in range(n):
        tx, ty = s % cols, s // cols
        img[ty * R:(ty + 1) * R, tx * R:(tx + 1) * R] = np.clip(np.round(maps[s] * 255.0), 0, 255).astype(np.uint8)
    return img, cols


def pack_shadow_maps(maps):
    """(n, R, R) -> atlas (rows*R, cols*R, 4): four lamps per tile (channels)."""
    n = maps.shape[0]
    R = maps.shape[1] if n else 1
    tiles = max((n + 3) // 4, 1)
    cols = min(tiles, 16)
    rows = (tiles + cols - 1) // cols
    img = np.full((rows * R, cols * R, 4), 60000.0, np.float32)
    for s in range(n):
        ti, ch = s // 4, s % 4
        tx, ty = ti % cols, ti // cols
        img[ty * R:(ty + 1) * R, tx * R:(tx + 1) * R, ch] = maps[s]
    return img, R, cols


def pack_volumes(res):
    """Sparse packing.  The probe grid is cut into BRICK^3 bricks; only bricks
    with at least one valid probe are stored, side by side in an atlas.
    A small indirection volume maps brick -> atlas position (w = 1 if stored).
    Returns (indirection (Z,Y,X,4), [8 atlas volumes (Z,Y,X,4)], info)."""
    eind = res["eind"]        # (X,Y,Z,3,4)
    sh = res["shadow"]        # (X,Y,Z,2,4)
    leng = res["leng"]        # (X,Y,Z,3,4)
    valid = res["valid"]
    filled = res.get("filled", valid > 0)
    dun = sh[..., 1, :].copy()
    c0 = np.abs(dun[..., 0]) + 1e-6
    # D_un c0 carries the probe state: > 0 valid, < 0 filled by dilation
    # (fallback where no valid probe is near), -60000 no data
    dun[..., 0] = np.where(valid > 0, c0, np.where(filled, -c0, -60000.0))
    vols = [eind[..., 0, :], eind[..., 1, :], eind[..., 2, :], sh[..., 0, :], dun,
            leng[..., 0, :], leng[..., 1, :], leng[..., 2, :]]
    # optional volumes of newer bakes: share = which lamps the bounced light
    # comes from (baker.pack_share), ao = baked ambient occlusion (baker.probe_ao)
    # win0..2 = window light (rgb L1, baker: sky seen through window glass)
    extra = [k for k in ("share", "ao", "reach0", "reach1", "reach2", "win0", "win1", "win2") if k in res]
    vols += [res[k] for k in extra]
    ind, out, info = pack_bricks(vols, valid, filled, res["vis"], state_vol=4)
    # pack_bricks returns the volumes in order, then vis
    n = len(vols)
    info["extra"] = {k: out[8 + j] for j, k in enumerate(extra)}
    return ind, out[:8] + [out[n]], info


def pack_bricks(vols, valid, filled, vis, state_vol):
    """vols: list of (X,Y,Z,4) volumes; vols[state_vol][...,0] < -30000 = no data."""
    dims = np.array(valid.shape)
    bd = (dims + BRICK - 1) // BRICK
    kept = []
    for bx in range(bd[0]):
        for by in range(bd[1]):
            for bz in range(bd[2]):
                sl = filled[bx * BRICK:(bx + 1) * BRICK, by * BRICK:(by + 1) * BRICK, bz * BRICK:(bz + 1) * BRICK]
                if sl.any():
                    kept.append((bx, by, bz))
    k = max(len(kept), 1)
    ax = int(np.ceil(k ** (1.0 / 3.0)))
    ay = ax
    az = int(np.ceil(k / (ax * ay)))
    ind = np.zeros((*bd, 4), np.float32)
    atl = [np.zeros((ax * BRICK, ay * BRICK, az * BRICK, 4), np.float32) for _ in vols]
    atl[state_vol][..., 0] = -60000.0  # padding: no data
    for i, (bx, by, bz) in enumerate(kept):
        px, py, pz = i % ax, (i // ax) % ay, i // (ax * ay)
        ind[bx, by, bz] = (px, py, pz, 1.0)
        src = (slice(bx * BRICK, min((bx + 1) * BRICK, dims[0])),
               slice(by * BRICK, min((by + 1) * BRICK, dims[1])),
               slice(bz * BRICK, min((bz + 1) * BRICK, dims[2])))
        n = [s.stop - s.start for s in src]
        dst = (slice(px * BRICK, px * BRICK + n[0]),
               slice(py * BRICK, py * BRICK + n[1]),
               slice(pz * BRICK, pz * BRICK + n[2]))
        for a, v in zip(atl, vols):
            a[dst] = v[src]
    # visibility atlas: per probe OCT x OCT mean distances, four per RGBA
    # texel -> OCT x OCT/4 RGBA texels: x = probe.x*OCT + tu,
    # y = probe.y*OCT/4 + tv//4, channel tv%4
    # vis: (X,Y,Z,OCT*OCT)
    OCT = int(round(np.sqrt(vis.shape[3])))
    A = np.array([ax, ay, az]) * BRICK
    pv = np.full((A[0], A[1], A[2], OCT, OCT), 2.0, np.float32)  # probe atlas, tv, tu
    for i, (bx, by, bz) in enumerate(kept):
        px, py, pz = i % ax, (i // ax) % ay, i // (ax * ay)
        src = (slice(bx * BRICK, min((bx + 1) * BRICK, dims[0])),
               slice(by * BRICK, min((by + 1) * BRICK, dims[1])),
               slice(bz * BRICK, min((bz + 1) * BRICK, dims[2])))
        n = [s.stop - s.start for s in src]
        dst = (slice(px * BRICK, px * BRICK + n[0]),
               slice(py * BRICK, py * BRICK + n[1]),
               slice(pz * BRICK, pz * BRICK + n[2]))
        pv[dst] = vis[src].reshape(n[0], n[1], n[2], OCT, OCT)
    q = pv.reshape(A[0], A[1], A[2], OCT // 4, 4, OCT)       # X,Y,Z,row,ch,tu
    q = q.transpose(0, 5, 1, 3, 2, 4)                         # X,tu,Y,row,Z,ch
    visvol = q.reshape(A[0] * OCT, A[1] * OCT // 4, A[2], 4)
    tr = lambda v: np.transpose(v, (2, 1, 0, 3))  # (X,Y,Z,4) -> (Z,Y,X,4)  # noqa: E731
    info = dict(bricks=bd, atlas=A, kept=len(kept))
    return tr(ind), [tr(a) for a in atl] + [tr(visvol)], info


# --------------------------------------------------------------------------
# naming
# --------------------------------------------------------------------------
def shader_name(cell_name):
    slug = re.sub(r"[^a-z0-9]+", "_", cell_name.lower()).strip("_")[:40]
    h = hashlib.md5(cell_name.lower().encode("utf-8")).hexdigest()[:8]
    return f"igi_{slug}_{h}"


# --------------------------------------------------------------------------
# shader
# --------------------------------------------------------------------------
SHADER_TEMPLATE = open(os.path.join(HERE, "shader_template.omwfx"), encoding="utf-8").read()
FLICKER_PASS = open(os.path.join(HERE, "flicker_pass.omwfx"), encoding="utf-8").read()
# near field indirect light (ssgi + out passes), shared by both templates
# debug readout (font and labels, made by make_readout.py), used by the out pass and igi_exposure
READOUT = open(os.path.join(HERE, "readout.glsl"), encoding="utf-8").read()
SSGI_PASS = open(os.path.join(HERE, "ssgi_pass.omwfx"), encoding="utf-8").read().replace("@READOUT@", READOUT)


def smaa_text():
    """igi_smaa.omwfx: smaa_template.omwfx with SMAA.hlsl (reference, MIT)
    filled in, its comments removed (braces in comments would confuse the
    OMWFX block parser)."""
    import re
    with open(os.path.join(HERE, "smaa", "SMAA.hlsl"), encoding="latin-1") as f:
        src = f.read()
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    src = "\n".join(line for line in src.splitlines() if line.strip())
    # OMWFX puts the shared block into the vertex shaders too, and NVIDIA
    # refuses discard there. The only discards are in the three reference
    # edge detectors (all return float2), which our edges pass does not use.
    src = src.replace("discard;", "return float2(0.0, 0.0);")
    with open(os.path.join(HERE, "smaa_template.omwfx"), encoding="utf-8") as f:
        return f.read().replace("@SMAA_HLSL@", src)


def write_smaa(out_dir):
    """igi_smaa.omwfx and its two lookup textures into the mod folder."""
    sh_dir = os.path.join(out_dir, "shaders")
    tex_dir = os.path.join(out_dir, "textures", "interiorgi")
    os.makedirs(sh_dir, exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)
    with open(os.path.join(sh_dir, "igi_smaa.omwfx"), "w", encoding="utf-8", newline="\n") as f:
        f.write(smaa_text())
    for name in ("igi_smaa_area.dds", "igi_smaa_search.dds"):
        shutil.copyfile(os.path.join(HERE, "smaa", name), os.path.join(tex_dir, name))


def exposure_text():
    """igi_exposure.omwfx with the readout code filled in"""
    with open(os.path.join(HERE, "exposure.omwfx"), encoding="utf-8") as src:
        return src.read().replace("@READOUT@", READOUT)
FLICKER_TEMPLATE = open(os.path.join(HERE, "flicker_template.omwfx"), encoding="utf-8").read()
FLICKER_SHADER = "igi_flicker"


def flicker_type(flags):
    up = (flags or "").upper()
    return (2 if "FLICKER_SLOW" in up else 1 if "FLICKER" in up else
            4 if "PULSE_SLOW" in up else 3 if "PULSE" in up else 0)


def _flick_items(entries, text):
    """entries: list of (pos, type, seed)."""
    items = [f"vec4({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}, {ft * 1000.0 + sd:.1f})" for p, ft, sd in entries]
    if not items:
        items = ["vec4(1e9, 1e9, 1e9, 0.0)"]
    text = text.replace("@NFLICK@", str(len(items)))
    text = text.replace("@LSIZE@", ", ".join(["0.0"] * len(items)))
    return text.replace("@FLICK@", ",\n        ".join(items))


def _flick_items_raw(entries, text):
    """entries: list of (pos, w, size)."""
    items = [f"vec4({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}, {float(w):.1f})" for p, w, _s in entries]
    sizes = [f"{float(sz):.2f}" for _p, _w, sz in entries]
    if not items:
        items = ["vec4(1e9, 1e9, 1e9, 0.0)"]
        sizes = ["0.0"]
    text = text.replace("@NFLICK@", str(len(items)))
    text = text.replace("@LSIZE@", ", ".join(sizes))
    return text.replace("@FLICK@", ",\n        ".join(items))


def write_flicker_shader(out_dir):
    sh_dir = os.path.join(out_dir, "shaders")
    os.makedirs(sh_dir, exist_ok=True)
    text = FLICKER_TEMPLATE.replace("@FLICKPASS@", FLICKER_PASS)
    text = _flick_items([], text).replace("@RT@", "RT_" + FLICKER_SHADER)
    with open(os.path.join(sh_dir, FLICKER_SHADER + ".omwfx"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def set_share(text):
    """#define IGI_SHARE / IGI_AO / IGI_DEEP 1 when the shader has the igiShare /
    igiAO / igiDeep sampler (bakes since 07.11.2026: per-lamp share of the
    bounced light, baked ambient occlusion, deep shadow maps; older bakes:
    0); IGI_REACH = number of igiReach volumes (14.11.2026)"""
    for define, smp in (("IGI_SHARE", "igiShare"), ("IGI_AO", "igiAO"), ("IGI_DEEP", "igiDeep"),
                        ("IGI_WIN", "igiWin0")):
        on = re.search(r"^sampler_[23]d " + smp + r" \{", text, re.M) is not None
        # every copy (the main pass and the mask pass)
        text = re.sub(r"^(\s*)#define " + define + r" \d+", r"\g<1>#define " + define + " " + ("1" if on else "0"),
                      text, flags=re.M)
    # IGI_REACH = number of lamp reach volumes (igiReach0..2, baker.reach_volumes)
    nr = sum(1 for j in range(3) if re.search(r"^sampler_3d igiReach%d \{" % j, text, re.M))
    text = re.sub(r"^(\s*)#define IGI_REACH \d+", r"\g<1>#define IGI_REACH %d" % nr, text, flags=re.M)
    return text


GREY_MARK = "// InteriorGI debug bake: every surface grey (albedo 0.5)"


def mark_grey(text, grey):
    """The grey debug bake (bake_interiors --grey) is marked by a first
    line; is_current() then treats the cell as not baked (a normal bake
    replaces it) and the map shows it in its own colour."""
    text = text.replace("    " + GREY_MARK + "\n", "")
    if not grey:
        return text
    # inside the main pass's code (a comment outside a block is not OMWFX)
    i = text.index("    // Interior GI for ")
    return text[:i] + "    " + GREY_MARK + "\n" + text[i:]


def write_cell(out_dir, cell_name, res, lights=(), light_int=None, grey=False):
    name = shader_name(cell_name)
    tex_dir = os.path.join(out_dir, "textures", "interiorgi")
    sh_dir = os.path.join(out_dir, "shaders")
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(sh_dir, exist_ok=True)
    ind, vols, info = pack_volumes(res)
    samplers = []

    def add_sampler(sampler, fn, v):
        write_dds_volume_rgba16f(os.path.join(tex_dir, fn), v)
        samplers.append(
            f"sampler_3d {sampler} {{\n"
            f"    source = \"textures/interiorgi/{fn}\";\n"
            f"    min_filter = nearest;\n    mag_filter = nearest;\n"
            f"    wrap_s = clamp_to_edge;\n    wrap_t = clamp_to_edge;\n    wrap_r = clamp_to_edge;\n}}\n")

    add_sampler("igiInd", f"{name}_ind.dds", ind)
    for k, v in enumerate(vols[:8]):
        add_sampler(f"igiTex{k}", f"{name}_{k}.dds", v)
    add_sampler("igiVis", f"{name}_vis.dds", vols[8])
    if "share" in info["extra"]:
        add_sampler("igiShare", f"{name}_share.dds", info["extra"]["share"])
    if "ao" in info["extra"]:
        add_sampler("igiAO", f"{name}_ao.dds", info["extra"]["ao"])
    for j in range(3):
        if f"reach{j}" in info["extra"]:
            add_sampler(f"igiReach{j}", f"{name}_reach{j}.dds", info["extra"][f"reach{j}"])
    if "win0" in info["extra"]:
        for c in range(3):
            add_sampler(f"igiWin{c}", f"{name}_win{c}.dds", info["extra"][f"win{c}"])
    smaps = res.get("shadow_maps", np.zeros((0, 1, 1), np.float32))
    simg, sres, scols = pack_shadow_maps(smaps)
    write_dds_2d_rgba16f(os.path.join(tex_dir, f"{name}_shadow.dds"), simg)
    samplers.append(
        f"sampler_2d igiShadow {{\n"
        f"    source = \"textures/interiorgi/{name}_shadow.dds\";\n"
        f"    min_filter = nearest;\n    mag_filter = nearest;\n"
        f"    wrap_s = clamp_to_edge;\n    wrap_t = clamp_to_edge;\n}}\n")
    dmaps = res.get("deep_maps")
    deep_cols = 1
    if dmaps is not None and len(dmaps):
        dimg, deep_cols = pack_deep_maps(dmaps, scols)
        write_dds_2d_rgba8(os.path.join(tex_dir, f"{name}_deep.dds"), dimg)
        samplers.append(
            f"sampler_2d igiDeep {{\n"
            f"    source = \"textures/interiorgi/{name}_deep.dds\";\n"
            f"    min_filter = nearest;\n    mag_filter = nearest;\n"
            f"    wrap_s = clamp_to_edge;\n    wrap_t = clamp_to_edge;\n}}\n")
    o = res["origin"]
    vec = lambda a: f"vec3({float(a[0]):.4f}, {float(a[1]):.4f}, {float(a[2]):.4f})"  # noqa: E731
    text = expand_ext(SHADER_TEMPLATE, "RT_" + name + "_cm").replace("@FLICKPASS@", FLICKER_PASS)
    text = text.replace("@SAMPLERS@", "\n".join(samplers))
    text = text.replace("@CELL@", cell_name.replace('"', "'"))
    text = text.replace("@ORIGIN@", vec(o))
    text = text.replace("@SPACING@", f"{res['spacing']:.4f}")
    text = text.replace("@DIMS@", vec(res["dims"]))
    text = text.replace("@BDIMS@", vec(info["bricks"]))
    text = text.replace("@ADIMS@", vec(info["atlas"]))
    text = text.replace("@BRICK@", f"{float(BRICK):.1f}")
    # baked lamp list: position, shadow map slot * 8 + flicker type
    slots = list(res.get("shadow_lights", []))
    items = [(lights[li]["pos"], s * 8 + int(lights[li].get("ftype") or 0), float(lights[li].get("size") or 0.0))
             for s, li in enumerate(slots)]
    text = _flick_items_raw(items, text)
    # baked lamps for the direct light (index = shadow slot)
    lp, lc = [], []
    for s_, li in enumerate(slots):
        L = lights[li]
        I = light_int[li] if light_int is not None else np.zeros(3)
        lp.append(f"vec4({L['pos'][0]:.2f}, {L['pos'][1]:.2f}, {L['pos'][2]:.2f}, {float(L['radius']):.1f})")
        lc.append(f"vec4({I[0]:.6g}, {I[1]:.6g}, {I[2]:.6g}, {float(L.get('size') or 0.0):.2f})")
    if not lp:
        lp, lc = [NO_LAMP], ["vec4(0.0)"]
    text = text.replace("@NLAMP@", str(len(lp)))
    text = text.replace("@LAMP_POS@", ",\n        ".join(lp)).replace("@LAMP_COL@", ",\n        ".join(lc))
    text = text.replace("@SH_RES@", f"{float(sres):.1f}").replace("@SH_COLS@", f"{float(scols):.1f}")
    text = text.replace("@DEEP_COLS@", f"{float(deep_cols):.1f}")
    text = text.replace("@SH_ATLAS@", f"vec2({float(simg.shape[1]):.1f}, {float(simg.shape[0]):.1f})")
    text = text.replace("@RT@", "RT_" + name)
    text = set_share(text)
    # interiors have no sun: no terrain sun map (the sampler made every
    # interior shader load the island-wide map)
    text = set_terrain(text, None)
    text = mark_grey(text, grey)
    print(f"  stored {info['kept']} bricks, atlas {tuple(info['atlas'])}")
    with open(os.path.join(sh_dir, name + ".omwfx"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return name


# --------------------------------------------------------------------------
# Lua + omwscripts
# --------------------------------------------------------------------------
# bumped whenever the lighting model changes; older shaders are baked again
MODEL_VERSION = "0.6"


NO_LAMP = "vec4(0.0, 0.0, -1e9, 1.0)"   # the lamp list's placeholder when a cell has no baked lamps


def is_current(shader_path):
    """True if a cell shader exists, was made with the current lighting model
    and has all baked data the shader uses now.  Interior data added since:
    the per-probe lamp shares (igiShare, 07.11.2026); bakes before it, and
    before the NIF root fix of the same day, are baked again.  Since then:
    baked AO, deep shadow maps (08.11), lamp reach per probe (14.11)."""
    try:
        with open(shader_path, encoding="utf-8") as f:
            s = f.read()
    except OSError:
        return False
    if GREY_MARK in s:
        return False   # grey debug bake: a normal bake replaces it
    # no baked lamps: the lamp list holds one placeholder far below (write_shader),
    # so NLAMP is 1 there, and there are no deep maps or reach volumes to have
    no_lamps = "const int NLAMP = 0;" in s or NO_LAMP in s
    return f'version = "{MODEL_VERSION}";' in s and "sampler_3d igiShare {" in s and "sampler_3d igiAO {" in s \
        and ("sampler_2d igiDeep {" in s or no_lamps) \
        and ("sampler_3d igiReach0 {" in s or no_lamps)


def write_cells(out_dir, mapping):
    """Adds the cells of this run to the list of all baked cells (cells.json,
    kept over runs: baking Vivec after Caldera keeps Caldera) and writes
    cells.lua from it.  Cells whose shader file is gone are dropped.
    Returns the full mapping (cell name -> shader)."""
    import json
    sdir = os.path.join(out_dir, "scripts", "interiorgi")
    os.makedirs(sdir, exist_ok=True)
    reg_path = os.path.join(out_dir, "cells.json")
    reg = {}
    if os.path.exists(reg_path):
        with open(reg_path, encoding="utf-8") as f:
            reg = json.load(f)
    # cells baked before (by an older baker, or by a run whose list was
    # lost): every cell shader names its cell in its description
    sh_dir = os.path.join(out_dir, "shaders")
    known = set(reg.values())
    for p in glob.glob(os.path.join(sh_dir, "igi_*.omwfx")):
        sh = os.path.splitext(os.path.basename(p))[0]
        if sh in known or sh.startswith("igi_ext_") or sh in ("igi_exposure", "igi_flicker"):
            continue
        with open(p, encoding="utf-8") as f:
            m = re.search(r'description = "Baked physical interior lighting: (.*)";', f.read())
        if m:
            reg.setdefault(m.group(1).lower(), sh)
    for cell, sh in mapping.items():
        reg[cell.lower()] = sh
    reg = {c: sh for c, sh in reg.items()
           if os.path.exists(os.path.join(out_dir, "shaders", sh + ".omwfx"))}
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1, ensure_ascii=False)
    lines = ["-- generated: interior cell name (lower case) -> post shader", "return {"]
    for cell, sh in sorted(reg.items()):
        key = cell.lower().replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'    ["{key}"] = "{sh}",')
    lines.append("}")
    with open(os.path.join(sdir, "cells.lua"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return reg


def write_ambient(out_dir, full, cells):
    """scripts/interiorgi/ambient.lua: the designer's ambient colour (sRGB
    0..1) of every baked interior, by lower case cell name.  InteriorGI.esp
    replaces it in the game by a grey carrier (tes3.CARRIER_AMBIENT); the
    cell shader still needs it for uLampHue."""
    sdir = os.path.join(out_dir, "scripts", "interiorgi")
    os.makedirs(sdir, exist_ok=True)
    out = ["-- generated: cell name (lower case) -> designer's ambient colour, sRGB 0..1", "return {"]
    for c in sorted(cells or [], key=lambda c: c["name"].lower()):
        key = c["name"].lower()
        if key not in full:
            continue
        a = (c.get("atmosphere_data") or {}).get("ambient_color")
        if not a:
            continue
        k = key.replace("\\", "\\\\").replace('"', '\\"')
        out.append(f'    ["{k}"] = {{ {a[0] / 255:.4f}, {a[1] / 255:.4f}, {a[2] / 255:.4f} }},')
    out.append("}")
    with open(os.path.join(sdir, "ambient.lua"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def update_ambient(out_dir, encoding="win1252"):
    """For a rebuild: an InteriorGI.esp written before the carrier ambient
    still holds each cell's designer ambient; move those colours to
    ambient.lua (merged with what is there) and set the carrier in the ESP."""
    import tes3
    esp = os.path.join(out_dir, "InteriorGI.esp")
    if not os.path.exists(esp):
        return 0
    if not tes3.USE_CARRIER:
        # carrier off: put the designer colours back (from ambient.lua)
        path = os.path.join(out_dir, "scripts", "interiorgi", "ambient.lua")
        if not os.path.exists(path):
            return 0
        cols = {}
        for m in re.finditer(r'\["(.*?)"\] = \{ ([\d.]+), ([\d.]+), ([\d.]+) \}', open(path, encoding="utf-8").read()):
            cols[m.group(1)] = tuple(int(round(float(m.group(k)) * 255.0)) for k in (2, 3, 4))
        return -tes3.restore_ambient(esp, cols, encoding)
    found = tes3.patch_ambient(esp, encoding)
    if not found:
        return 0
    path = os.path.join(out_dir, "scripts", "interiorgi", "ambient.lua")
    known = {}
    if os.path.exists(path):
        for m in re.finditer(r'\["(.*?)"\] = \{ ([\d.]+), ([\d.]+), ([\d.]+) \}', open(path, encoding="utf-8").read()):
            known[m.group(1)] = tuple(float(m.group(k)) for k in (2, 3, 4))
    for name, rgb in found.items():
        known.setdefault(name, tuple(v / 255.0 for v in rgb))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = ["-- generated: cell name (lower case) -> designer's ambient colour, sRGB 0..1", "return {"]
    for name in sorted(known):
        k = name.replace("\\", "\\\\").replace('"', '\\"')
        r, g, b = known[name]
        out.append(f'    ["{k}"] = {{ {r:.4f}, {g:.4f}, {b:.4f} }},')
    out.append("}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    return len(found)


def write_lua(out_dir, mapping, records=None, cells=None):
    sdir = os.path.join(out_dir, "scripts", "interiorgi")
    os.makedirs(sdir, exist_ok=True)
    full = write_cells(out_dir, mapping)
    if cells is not None:
        write_ambient(out_dir, full, cells)
    # light record id -> flicker type, from the records before InteriorGI.esp
    # removes the flags (the script needs it to find flickering lights)
    fl = ["-- generated: light record id (lower case) -> flicker type", "-- 1 flicker, 2 slow flicker, 3 pulse, 4 slow pulse", "return {"]
    for r in sorted((records or {}).values(), key=lambda r: r["id"].lower()):
        if r.get("type") != "Light":
            continue
        ft = flicker_type(r.get("data", {}).get("flags", ""))
        if ft:
            key = r["id"].lower().replace("\\", "\\\\").replace('"', '\\"')
            fl.append(f'    ["{key}"] = {ft},')
    fl.append("}")
    with open(os.path.join(sdir, "flicker.lua"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(fl) + "\n")
    write_flicker_shader(out_dir)
    # eye adaptation, used everywhere (static file)
    sh_dir = os.path.join(out_dir, "shaders")
    os.makedirs(sh_dir, exist_ok=True)
    with open(os.path.join(sh_dir, "igi_exposure.omwfx"), "w", encoding="utf-8", newline="\n") as f:
        f.write(exposure_text())
    write_smaa(out_dir)
    write_exterior_default(out_dir)
    with open(os.path.join(HERE, "player.lua"), encoding="utf-8") as src:
        player = src.read()
    with open(os.path.join(sdir, "player.lua"), "w", encoding="utf-8", newline="\n") as f:
        f.write(player)
    write_scripts(out_dir)
    copy_l10n(out_dir)
    return full


SCRIPTS = ("player.lua", "moons.lua", "moonmath.lua", "menu.lua")


def write_scripts(out_dir):
    """player.lua (cell shaders, settings), moons.lua + moonmath.lua (night
    light from the moons), menu.lua (list renderer of the settings) and
    their registration"""
    sdir = os.path.join(out_dir, "scripts", "interiorgi")
    os.makedirs(sdir, exist_ok=True)
    for fn in SCRIPTS:
        with open(os.path.join(HERE, fn), encoding="utf-8") as src:
            t = src.read()
        with open(os.path.join(sdir, fn), "w", encoding="utf-8", newline="\n") as f:
            f.write(t)
    with open(os.path.join(out_dir, "InteriorGI.omwscripts"), "w", encoding="utf-8", newline="\n") as f:
        f.write("MENU: scripts/interiorgi/menu.lua\nPLAYER: scripts/interiorgi/player.lua\nPLAYER: scripts/interiorgi/moons.lua\n")
    write_sun_flash(out_dir)
    copy_luts(out_dir)


def write_sun_flash(out_dir):
    """Empty (fully transparent) replacement of the engine's sun flash
    texture.  OpenMW draws the flash around the sun AFTER the scene with the
    depth test off (skyutil.cpp, Sun::createSunFlash), so the glow lies over
    houses and hills in front of the sun and whitens them.  The glow of the
    sky around the sun comes from the eye adaptation and the tone curve
    (igi_exposure), so the flash quad is not needed."""
    d = os.path.join(out_dir, "textures")
    os.makedirs(d, exist_ok=True)
    w = h = 4
    header = struct.pack("<4sIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8, h, w, w * 4, 0, 1)
    header += b"\0" * 44
    pixfmt = struct.pack("<IIIIIIII", 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    caps = struct.pack("<IIIII", 0x1000, 0, 0, 0, 0)
    with open(os.path.join(d, "tx_sun_flash_grey_05.dds"), "wb") as f:
        f.write(header + pixfmt + caps + bytes(w * h * 4))



def copy_luts(out_dir):
    """colour grading LUTs used by igi_exposure (fit_lut.py)"""
    src = os.path.join(HERE, "luts")
    dst = os.path.join(out_dir, "textures", "interiorgi")
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(src):
        if fn.endswith(".dds"):
            with open(os.path.join(src, fn), "rb") as f:
                b = f.read()
            with open(os.path.join(dst, fn), "wb") as f:
                f.write(b)


def copy_l10n(out_dir):
    """texts of the in-game settings page"""
    src = os.path.join(HERE, "l10n", "InteriorGI")
    dst = os.path.join(out_dir, "l10n", "InteriorGI")
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(src):
        with open(os.path.join(src, fn), encoding="utf-8") as f:
            t = f.read()
        with open(os.path.join(dst, fn), "w", encoding="utf-8", newline="\n") as f:
            f.write(t)


# --------------------------------------------------------------------------
# ESP: interior sunlight off (it is light that comes from nowhere)
# --------------------------------------------------------------------------
def write_esp(out_dir, cells, masters, tes3conv=None, records=None, encoding="win1252", flames_over=None):
    """cells: interior cell records that were baked (their header is copied
    with the sunlight set to zero, no references: OpenMW keeps the masters'
    references).  Light records with flicker/pulse flags are copied with
    those flags removed (engine flicker off).  masters: [(name, size)]."""
    import tes3
    out_cells = [c for c in cells if c.get("raw_header")]
    lights = []
    strip = 0x008 | 0x040 | 0x080 | 0x100
    for r in (records or {}).values():
        if r.get("type") != "Light" or "raw" not in r:
            continue
        bits = r["data"]["flag_bits"]
        fo = (flames_over or {}).get(r["id"].lower())
        if bits & strip or fo:
            r2 = dict(r)
            r2["data"] = dict(r["data"], flag_bits=bits & ~strip)
            if fo:   # physical flame (flames.py): radius and colour for the engine
                r2["data"]["radius_new"], r2["data"]["color_new"] = fo
            lights.append(r2)
    # masters: only the files the written records come from (the cells' and
    # the lights'), in load order.  Listing every content file made the ESP
    # demand plugins it does not use (a sound mod loaded after it: OpenMW
    # refuses to start).  masters given as (name, size) are kept as they are.
    if masters and len(masters[0]) == 3:
        need = set()
        for c in out_cells:
            need.update(c.get("src_files", []))
        for r in lights:
            need.add(r.get("src", -1))
        if -1 in need:
            masters = [(n, sz) for n, sz, fi in masters]
        else:
            masters = [(n, sz) for n, sz, fi in masters if fi in need]
    tes3.write_plugin(os.path.join(out_dir, "InteriorGI.esp"), masters, out_cells, lights,
                      "InteriorGI", "Interior sunlight set to zero, engine light flicker off, physical flames (InteriorGI).",
                      encoding)


# --------------------------------------------------------------------------
# exteriors
# --------------------------------------------------------------------------
EXT_TEMPLATE = open(os.path.join(HERE, "ext_template.omwfx"), encoding="utf-8").read()
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def exterior_name(region):
    slug = re.sub(r"[^a-z0-9]+", "_", region.lower()).strip("_")[:40]
    h = hashlib.md5(("ext:" + region.lower()).encode("utf-8")).hexdigest()[:8]
    return f"igi_ext_{slug}_{h}"


def write_exterior(out_dir, region, res, match_sun=True, global_shader=False, name=None, hres=None):
    """Volumes: 0 sky visibility L1 (c0 carries the probe state), 1 sky bounce
    luminance L1, 2 sky bounce colour, 3 sun bounce colour, 4.. sun bounce
    luminance L1 per sun position."""
    name = name or exterior_name(region)
    tex_dir = os.path.join(out_dir, "textures", "interiorgi")
    sh_dir = os.path.join(out_dir, "shaders")
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(sh_dir, exist_ok=True)
    valid = res["valid"]
    filled = res["filled"]
    vsky = res["vsky"].astype(np.float32).copy()             # (X,Y,Z,4)
    ssky = res["ssky"].astype(np.float32)                    # (X,Y,Z,3,4)
    sun = np.asarray(res["sun"], dtype=np.float32)           # (X,Y,Z,K,3,4), no copy (can be GBs)
    K = sun.shape[3]
    bsky = ssky - vsky[..., None, :]
    bsky_l = np.einsum("c,xyzcj->xyzj", LUM, bsky)
    ch_sky = np.ones(valid.shape + (4,), np.float32)
    ch_sky[..., :3] = bsky[..., :, 0] / np.maximum(bsky_l[..., 0:1], 1e-6)
    sun_l = np.einsum("c,xyzkcj->xyzkj", LUM, sun)
    # Colour of the sun bounce.  Measured (Caldera, Seyda Neen, 01.11): it
    # hardly changes during the day (median dE 0.3-0.9 for orbit -0.5..0.5),
    # but near the horizon the sun lights the walls of one side only and the
    # colour does change (median dE 4-10).  So: one colour for the day
    # positions, an own colour for the two positions at each end.
    day_k, end_k = sun_colour_groups(K)
    ch_sun = np.ones(valid.shape + (4,), np.float32)
    tot = np.zeros(valid.shape + (3,), np.float32)           # (X,Y,Z,3), summed without copying sun
    lday = np.zeros(valid.shape, np.float32)                 # (X,Y,Z)
    for k in day_k:
        tot += sun[..., k, :, 0]
        lday += sun_l[..., k, 0]
    ch_sun[..., :3] = tot / np.maximum(lday[..., None], 1e-6)
    ch_sun[..., :3] = np.where(lday[..., None] > 1e-6, ch_sun[..., :3], 1.0)
    # end positions: colour of luminance 1 as (r, b); g follows from the
    # luminance.  Two positions per volume.
    endc = np.zeros(valid.shape + (len(end_k) * 2,), np.float32)
    for j, k in enumerate(end_k):
        lk = sun_l[..., k, 0]
        c = sun[..., k, :, 0] / np.maximum(lk[..., None], 1e-6)
        c = np.where(lk[..., None] > 1e-6, c, ch_sun[..., :3])
        endc[..., 2 * j] = c[..., 0]
        endc[..., 2 * j + 1] = c[..., 2]
    ch_sky[..., :3] = np.where(bsky_l[..., 0:1] > 1e-6, ch_sky[..., :3], 1.0)
    c0 = np.abs(vsky[..., 0]) + 1e-6
    vsky[..., 0] = np.where(valid > 0, c0, np.where(filled, -c0, -60000.0))
    vols = [vsky, bsky_l, ch_sky, ch_sun] + [sun_l[..., k, :] for k in range(K)]
    # direct sun visibility of the cell (for leaves), 4 sun positions per volume
    dsun = res.get("dsun")
    if dsun is None:
        dsun = np.ones(valid.shape + (K,), np.float32)
    # overcast sky visibility (ext_baker vsko): c1 in the 3 slots after the
    # sun positions (ND = ext_nd), c0 in the probe offsets' w
    vsko = res.get("vsko")
    if vsko is None:
        vsko = vsky.copy()
        vsko[..., 0] = np.abs(res["vsky"][..., 0])
    ND = ext_nd(K, True)
    dpad = np.ones(valid.shape + (ND * 4,), np.float32)
    dpad[..., :K] = dsun
    dpad[..., K:K + 3] = vsko[..., 1:4]
    vols += [dpad[..., 4 * j:4 * j + 4] for j in range(ND)]
    # offset of probes moved out of walls, in units of the spacing
    poff = res.get("poff")
    if poff is None:
        poff = np.zeros(valid.shape + (4,), np.float32)
    poff = poff.astype(np.float32).copy()
    poff[..., 3] = vsko[..., 0]
    vols.append(poff)
    poff_tex = 4 + K + ND
    NE = (len(end_k) * 2 + 3) // 4
    epad = np.ones(valid.shape + (NE * 4,), np.float32)
    epad[..., :endc.shape[-1]] = endc
    vols += [epad[..., 4 * j:4 * j + 4] for j in range(NE)]
    ind, packed, info = pack_bricks(vols, valid, filled, res["vis"], state_vol=0)
    samplers = []

    def add_sampler(sampler, fn, v):
        write_dds_volume_rgba16f(os.path.join(tex_dir, fn), v)
        samplers.append(
            f"sampler_3d {sampler} {{\n"
            f"    source = \"textures/interiorgi/{fn}\";\n"
            f"    min_filter = nearest;\n    mag_filter = nearest;\n"
            f"    wrap_s = clamp_to_edge;\n    wrap_t = clamp_to_edge;\n    wrap_r = clamp_to_edge;\n}}\n")

    add_sampler("igiInd", f"{name}_ind.dds", ind)
    for k, v in enumerate(packed[:-1]):
        add_sampler(f"igiTex{k}", f"{name}_{k}.dds", v)
    add_sampler("igiVis", f"{name}_vis.dds", packed[-1])
    # horizon maps (baked sun shadows), see horizon.py
    hconst = dict(HORIZON="0", HORIGIN="vec3(0.0)", HSPACING="1.0", HDIMS="vec3(1.0)", HBDIMS="vec3(1.0)",
                  HADIMS="vec3(1.0)", HNSTEP="31.0", HSDF="0")
    if hres is not None and len(hres["idx"]):
        import horizon
        hind, hatl, hinfo = horizon.pack(hres)
        for sname, fn, v in (("igiHInd", f"{name}_hind.dds", hind), ("igiHor", f"{name}_hor.dds", hatl)):
            write_dds_volume_rgba8(os.path.join(tex_dir, fn), v)
            samplers.append(
                f"sampler_3d {sname} {{\n"
                f"    source = \"textures/interiorgi/{fn}\";\n"
                f"    min_filter = nearest;\n    mag_filter = nearest;\n"
                f"    wrap_s = clamp_to_edge;\n    wrap_t = clamp_to_edge;\n    wrap_r = clamp_to_edge;\n}}\n")
        hconst = dict(HORIZON="1", HORIGIN=f"vec3({hres['origin'][0]:.2f}, {hres['origin'][1]:.2f}, {hres['origin'][2]:.2f})",
                      HSPACING=f"{hres['spacing']:.4f}",
                      HDIMS="vec3({:.1f}, {:.1f}, {:.1f})".format(*[float(x) for x in hres["dims"]]),
                      HBDIMS="vec3({:.1f}, {:.1f}, {:.1f})".format(*[float(x) for x in hinfo["bdims"]]),
                      HADIMS="vec3({:.1f}, {:.1f}, {:.1f})".format(*[float(x) for x in hinfo["adims"]]),
                      HNSTEP=f"{float(horizon.NSTEP):.1f}",
                      HSDF="3" if hres.get("moments") else ("2" if hres.get("sdf") else "0"))
        print(f"  horizon: {len(hres['idx'])} points, atlas {tuple(hinfo['adims'])}, "
              f"{'moment' if hres.get('moments') else 'distance' if hres.get('sdf') else 'bit'} format")
    fetch = "\n".join(f"        if (k == {k}) return omw_Texture3D(igiTex{4 + k}, t);" for k in range(K))
    comps = "xyzw"
    dfetch = "\n".join(f"        if (k == {k}) return omw_Texture3D(igiTex{4 + K + k // 4}, t).{comps[k % 4]};" for k in range(K))
    o = res["origin"]
    vec = lambda a: f"vec3({float(a[0]):.4f}, {float(a[1]):.4f}, {float(a[2]):.4f})"  # noqa: E731
    text = expand_ext(EXT_TEMPLATE, f"RT_{name}_cm").replace("@SAMPLERS@", "\n".join(samplers))
    text = text.replace("@SUNFETCH@", fetch)
    text = text.replace("@DSUNFETCH@", dfetch)
    text = text.replace("@POFFTEX@", f"igiTex{poff_tex}")
    text = text.replace("@SUNCOLFETCH@", sun_colour_fetch(K, poff_tex + 1))
    text = set_overcast(text, K, True)
    text = text.replace("@REGION@", region.replace('"', "'"))
    text = text.replace("@ORIGIN@", vec(o))
    text = text.replace("@SPACING@", f"{res['spacing']:.4f}")
    text = text.replace("@DIMS@", vec(res["dims"]))
    text = text.replace("@BDIMS@", vec(info["bricks"]))
    text = text.replace("@ADIMS@", vec(info["atlas"]))
    text = text.replace("@BRICK@", f"{float(BRICK):.1f}")
    text = text.replace("@NSUN@", f"{float(K):.1f}")
    text = text.replace("@MATCHSUN@", "true" if match_sun else "false")
    text = text.replace("@VERSION@", MODEL_VERSION)
    text = text.replace("@GLOBAL@", "true" if global_shader else "false")
    for k_, v_ in hconst.items():
        text = text.replace("@" + k_ + "@", v_)
    text = set_terrain(text, terrain_info(out_dir))
    print(f"  stored {info['kept']} bricks, atlas {tuple(info['atlas'])}")
    with open(os.path.join(sh_dir, name + ".omwfx"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    lo = res["origin"]
    hi = res["origin"] + (np.array(res["dims"]) - 1) * res["spacing"]
    return name, (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


TERRAIN_DDS = "igi_terrain_sun.dds"
TERRAIN_SAMPLER = (
    "sampler_2d igiTerrSun {\n"
    f"    source = \"textures/interiorgi/{TERRAIN_DDS}\";\n"
    "    min_filter = linear_mipmap_linear;\n    mag_filter = linear;\n"
    "    wrap_s = clamp_to_edge;\n    wrap_t = clamp_to_edge;\n}\n")


def terrain_info(out_dir):
    """the terrain sun map's geometry (terrain_bake.py) if it is in the mod folder, else None"""
    d = os.path.join(out_dir, "textures", "interiorgi")
    if not os.path.exists(os.path.join(d, TERRAIN_DDS)):
        return None
    try:
        with open(os.path.join(d, "igi_terrain_sun.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def terrain_consts(text):
    """the terrain sun map's geometry as written in a shader (for a rebuild), or None"""
    import re
    if "sampler_2d igiTerrSun " not in text:
        return None
    g = re.search(r"const vec4 TERR_GEOM = vec4\(([^)]*)\);", text)
    z = re.search(r"const vec2 TERR_SIZE = vec2\(([^)]*)\);", text)
    if not g or not z:
        return None
    gv = [float(x) for x in g.group(1).split(",")]
    zv = [float(x) for x in z.group(1).split(",")]
    if len(gv) != 4 or len(zv) != 2:
        return None
    return dict(origin=gv[:2], spacing=gv[2], gap=gv[3], size=zv)


def set_terrain(text, info):
    """Exterior shader text with the terrain sun map switched on (info: its
    geometry, terrain_info) or off (None): sampler first in the file or none,
    #define IGI_TERRAIN 1 or 0, the geometry constants."""
    import re
    # the block and the empty line a rebuild puts after every sampler
    text = re.sub(r"^sampler_2d igiTerr\w+ \{.*?^\}\n\n?", "", text, flags=re.S | re.M)
    text = text.replace("#define IGI_TERRAIN 1", "#define IGI_TERRAIN 0")
    if info is None:
        geom, size = "0.0, 0.0, 128.0, 8.0", "2.0"
    else:
        o = info["origin"]
        geom = f"{float(o[0]):.1f}, {float(o[1]):.1f}, {float(info['spacing']):.1f}, {float(info['gap']):.1f}"
        size = f"{float(info['size'][0]):.1f}, {float(info['size'][1]):.1f}"
    text = re.sub(r"const vec4 TERR_GEOM = vec4\([^)]*\);", f"const vec4 TERR_GEOM = vec4({geom});", text)
    text = re.sub(r"const vec2 TERR_SIZE = vec2\([^)]*\);", f"const vec2 TERR_SIZE = vec2({size});", text)
    if info is not None:
        text = TERRAIN_SAMPLER + text.replace("#define IGI_TERRAIN 0", "#define IGI_TERRAIN 1")
    return text


def expand_ext(template, rt_name):
    """Exterior template -> text with the mask pass filled in: the code
    between @@COMMON_BEGIN and @@COMMON_END of the main pass (constants and
    functions) is copied into the mask pass (@COMMON@; OMWFX compiles every
    pass on its own), @CMRT@ = the mask's render target, unique per shader."""
    template = template.replace("@SSGIPASS@", SSGI_PASS)
    a = template.index("    // @@COMMON_BEGIN")
    b = template.index("    // @@COMMON_END")
    common = template[template.index("\n", a) + 1:b]
    return template.replace("@COMMON@", common).replace("@CMRT@", rt_name)


def sun_colour_groups(K):
    """Sun positions sharing one bounce colour (the day) and the positions
    with an own colour (two at each end of the arc)."""
    end_k = [0, 1, K - 2, K - 1] if K >= 6 else []
    day_k = [k for k in range(K) if k not in end_k]
    return day_k, end_k


def sun_colour_fetch(K, first_tex):
    """GLSL lines returning the bounce colour of sun position k (shader
    function sunColour); first_tex = number of the first end-colour volume,
    None for bakes without them (all positions use the day colour)."""
    day_k, end_k = sun_colour_groups(K)
    if first_tex is None or not end_k:
        return ""
    lines = []
    for j, k in enumerate(end_k):
        tex = f"igiTex{first_tex + (2 * j) // 4}"
        comp = "xy" if (2 * j) % 4 == 0 else "zw"
        lines.append(f"        if (k == {k}) {{ vec2 rb = omw_Texture3D({tex}, t).{comp}; "
                     f"return vec3(rb.x, (1.0 - 0.2126 * rb.x - 0.0722 * rb.y) / 0.7152, rb.y); }}")
    return "\n".join(lines)


def ext_nd(K, overcast):
    """number of 4-channel volumes after the K sun bounce volumes: direct sun
    visibility per sun position, then (bakes since 17.11) the overcast sky
    visibility's c1 in 3 more slots"""
    return (K + 6) // 4 if overcast else (K + 3) // 4


def set_overcast(text, K, on):
    """#define IGI_OVERCAST and the fetch of the overcast sky visibility's c1
    (3 slots after the K direct sun visibilities, ext_nd)"""
    comps = "xyzw"
    if on:
        parts = [f"omw_Texture3D(igiTex{4 + K + s // 4}, t).{comps[s % 4]}" for s in range(K, K + 3)]
        fetch = "vec3(" + ", ".join(parts) + ")"
    else:
        fetch = "vec3(0.0)"
    text = text.replace("@OVCFETCH@", fetch)
    return text.replace("@OVC@", "1" if on else "0")


EXT_DEFAULT = "igi_ext_sky"


def write_exterior_default(out_dir, K=9, match_sun=True):
    """Shader for exteriors without baked probes: the same lighting model
    (sky light from the sky colour, open sky, ground albedo 0.2), no probes."""
    X, Y, Z = 2, 2, 2
    res = dict(origin=np.array([-1e7, -1e7, -1e7]), spacing=1.0, dims=np.array([X, Y, Z]),
               valid=np.zeros((X, Y, Z), np.uint8), filled=np.zeros((X, Y, Z), bool),
               vis=np.full((X, Y, Z, 64), 2.0, np.float32),
               vsky=np.zeros((X, Y, Z, 4), np.float32), ssky=np.zeros((X, Y, Z, 3, 4), np.float32),
               sun=np.zeros((X, Y, Z, K, 3, 4), np.float32))
    return write_exterior(out_dir, "open sky (no probes)", res, match_sun, global_shader=True, name=EXT_DEFAULT)
