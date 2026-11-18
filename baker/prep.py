"""Turn the scene dict from scene.build_cell into flat numba-ready arrays."""
import os

import numpy as np

from tracer import build_bvh


# Bounce reflectance of Morrowind textures.
#
# The game's textures are much darker than the materials they show: shading
# and dirt are painted in.  Measured (mean linear luminance, 15 textures of the
# replacement set in D:/NetFolder/textures): rock 0.03-0.06, dirt 0.03-0.05,
# wood 0.015-0.10, Ashlands rock 0.013, brick 0.30.  Real surfaces: see
# albedo_table.csv (sources in its header).
#
# Two corrections, both only for light reflected in the bake (what is drawn
# on screen does not change), both keep the pattern inside the texture:
#
# 1) The table (albedo_table.csv, --albedo-table): a texture whose name
#    matches a row gets the mean albedo of that row's material; the factor is
#    computed from the texture's own mean, so a replacement texture of
#    another brightness gets the same result.  The texture's brightness alone
#    cannot tell light stone painted dark from dark rock (both ~0.04): only
#    the name and a look at the texture can, that is what the table holds.
# 2) The curve, for textures not in the table (--no-albedo-lift turns it
#    off, --albedo-strength sets ALB_A): dark textures are lifted, bright ones
#    kept: the mean becomes ALB_A * sqrt(mean) (factor 1 .. ALB_KMAX).
#
# Textures from --albedo-dir (true albedo) are never changed.
ALB_LIFT = True
ALB_A = 0.6
ALB_KMAX = 6.0
TABLE = []          # [(pattern, albedo, material)], first match wins
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def load_table(path):
    """albedo_table.csv: lines 'texture;material;albedo[;note]', '#' = comment.
    texture: file name without folder and extension, * and ? allowed."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            p = [x.strip() for x in ln.split(";")]
            if len(p) < 3 or p[0].lower() == "texture":
                continue
            try:
                a = float(p[2].replace(",", "."))
            except ValueError:
                continue
            rows.append((p[0].lower(), a, p[1]))
    return rows


def configure(lift=None, strength=None, table=None):
    """Settings from the command line / GUI."""
    global ALB_LIFT, ALB_A, TABLE
    if lift is not None:
        ALB_LIFT = bool(lift)
    if strength is not None:
        ALB_A = float(strength)
    if table:
        TABLE = load_table(table)
        print(f"albedo table: {len(TABLE)} rows from {table}")
    elif table is not None:
        TABLE = []


def table_albedo(name):
    """(albedo, material) of the first table row matching the texture name."""
    import fnmatch
    import os
    if not name or not TABLE:
        return None
    stem = os.path.splitext(os.path.basename(name.replace("\\", "/")))[0].lower()
    for pat, a, mat in TABLE:
        if fnmatch.fnmatchcase(stem, pat):
            return a, mat
    return None


def texture_mean(block):
    """Mean linear luminance of one atlas texture (RGBA 0..1, sRGB)."""
    px = block.reshape(-1, 4)
    keep = px[:, 3] > 0.5
    if keep.sum() > 0.1 * len(px):
        px = px[keep]
    return float(np.mean((np.clip(px[:, :3], 0, 1) ** 2.2) @ LUM))


def texture_lift(block, name=None, y=None):
    """Factor for the linear albedo of one atlas texture.  y: mean of the
    texture as loaded (before material maps), else measured from block."""
    if y is None:
        y = texture_mean(block)
    if y <= 1e-4:
        return 1.0
    row = table_albedo(name)
    if row is not None:
        return float(np.clip(row[0] / y, 0.05, 50.0))
    if not ALB_LIFT or ALB_A <= 0:
        return 1.0
    return float(np.clip(ALB_A * np.sqrt(y) / y, 1.0, ALB_KMAX))


def albedo_calibration(atlas, mat_tex, true_albedo=(), tex_names=None, tex_means=None):
    """Per material factor on the linear texture albedo (see above).  Slot 0
    (no texture, plain white) and textures from --albedo-dir keep 1."""
    true_albedo = set(true_albedo)
    tex_names = tex_names or {}
    k_tex = np.ones(len(atlas), np.float32)
    for i in range(1, len(atlas)):
        if i in true_albedo:
            continue
        y = tex_means[i] if tex_means is not None and i < len(tex_means) else None
        k_tex[i] = texture_lift(atlas[i], tex_names.get(i), y)
    return k_tex[np.clip(mat_tex, 0, len(atlas) - 1)].astype(np.float32)


# Window glass of interiors (texture names, lower case, without extension):
# openings to the outside, lit by the sky behind them (baker: window light
# channel).  Not windows that glow by design (glow map / emissive material:
# those are emitters anyway).  Vanilla: the diamond leaded glass of the
# common and Nord houses (Caldera: 24 wall pieces in 8 interiors).  Not
# tx_window_pane: lantern glass.  More names: window_textures.txt next to
# this file, one per line.
WINDOW_TEXTURES = {"tx_window_diamond_01"}
try:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "window_textures.txt"), encoding="utf-8") as _f:
        WINDOW_TEXTURES |= {ln.strip().lower().rsplit(".", 1)[0] for ln in _f if ln.strip() and not ln.startswith("#")}
except OSError:
    pass
MAT_WINDOW = 8     # mat_flags bit


def is_window_texture(name):
    if not name:
        return False
    base = os.path.basename(str(name).replace("\\", "/")).lower().rsplit(".", 1)[0]
    return base in WINDOW_TEXTURES


def prepare(sc):
    mats = sc["materials"]
    sc["mat_tex"] = np.array([m[0] for m in mats] or [0], np.int32)
    sc["mat_glow"] = np.array([m[1] for m in mats] or [-1], np.int32)
    names = sc.get("tex_names") or {}
    flags = []
    for m in mats:
        f = (1 if m[2] else 0) | (2 if m[3] else 0) | (4 if m[5] else 0)
        if m[1] < 0 and is_window_texture(names.get(m[0])):
            f |= MAT_WINDOW
        flags.append(f)
    sc["mat_flags"] = np.array(flags or [0], np.int32)
    sc["mat_thr"] = np.array([m[4] for m in mats] or [0.0], np.float32)
    sc["verts"] = np.ascontiguousarray(sc["verts"], np.float64)
    sc["tris"] = np.ascontiguousarray(sc["tris"], np.int32)
    sc["uv"] = np.ascontiguousarray(sc["uv"], np.float32)
    sc["col"] = np.ascontiguousarray(np.clip(sc["col"], 0, None), np.float32)
    sc["emis"] = np.ascontiguousarray(np.clip(sc["emis"], 0, None), np.float32)
    sc["acol"] = np.ascontiguousarray(np.clip(sc["acol"], 0, None), np.float32)
    sc["tmat"] = np.ascontiguousarray(sc["tmat"], np.int32)
    sc["town"] = np.ascontiguousarray(sc["town"], np.int32)
    sc["atlas"] = np.ascontiguousarray(sc["atlas"], np.float32)
    sc["mat_kalb"] = albedo_calibration(sc["atlas"], sc["mat_tex"], sc.get("true_albedo", ()),
                                        sc.get("tex_names"), sc.get("tex_means"))
    bmin, bmax, ba, bb, order = build_bvh(sc["verts"], sc["tris"])
    sc.update(bmin=bmin, bmax=bmax, ba=ba, bb=bb, order=order)
    return sc
