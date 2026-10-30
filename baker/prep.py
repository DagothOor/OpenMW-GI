"""Turn the scene dict from scene.build_cell into flat numba-ready arrays."""
import numpy as np

from tracer import build_bvh


# Bounce reflectance of Morrowind textures.
#
# The game's textures are much darker than the materials they show: shading
# and dirt are painted in.  Measured (mean linear luminance, 15 textures of the
# replacement set in D:/NetFolder/textures, same within +-30 % as vanilla):
# rock 0.03-0.06, dirt 0.03-0.05, wood 0.015-0.10, Ashlands rock 0.013,
# cobblestone 0.17, brick 0.30.  Real surfaces: bare soil 0.17, worn asphalt
# 0.12, new concrete 0.55 (Wikipedia: Albedo), brick 0.13, charcoal 0.02
# (physicallybased.info); dry wood and most rock 0.1-0.3.
#
# Dark textures are therefore lifted for the bounces, bright ones are kept:
# the texture's mean becomes ALB_A * sqrt(mean) (factor 1 .. ALB_KMAX), the
# pattern inside the texture is kept.  This is an estimate until textures
# with true albedo exist (then use --albedo-dir and set ALB_A = 0).  It acts
# only on light reflected in the bake; what is drawn on screen does not change.
ALB_A = 0.6
ALB_KMAX = 6.0
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def texture_lift(block):
    """Factor for the linear albedo of one atlas texture (RGBA 0..1)."""
    if ALB_A <= 0:
        return 1.0
    px = block.reshape(-1, 4)
    keep = px[:, 3] > 0.5
    if keep.sum() > 0.1 * len(px):
        px = px[keep]
    y = float(np.mean((np.clip(px[:, :3], 0, 1) ** 2.2) @ LUM))
    if y <= 1e-4:
        return 1.0
    return float(np.clip(ALB_A * np.sqrt(y) / y, 1.0, ALB_KMAX))


def albedo_calibration(atlas, mat_tex, true_albedo=()):
    """Per material factor on the linear texture albedo (see above).  Slot 0
    (no texture, plain white) and textures from --albedo-dir keep 1."""
    true_albedo = set(true_albedo)
    k_tex = np.array([1.0] + [1.0 if i in true_albedo else texture_lift(atlas[i])
                              for i in range(1, len(atlas))], np.float32)
    return k_tex[np.clip(mat_tex, 0, len(atlas) - 1)].astype(np.float32)


def prepare(sc):
    mats = sc["materials"]
    sc["mat_tex"] = np.array([m[0] for m in mats] or [0], np.int32)
    sc["mat_glow"] = np.array([m[1] for m in mats] or [-1], np.int32)
    flags = []
    for m in mats:
        f = (1 if m[2] else 0) | (2 if m[3] else 0) | (4 if m[5] else 0)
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
    sc["mat_kalb"] = albedo_calibration(sc["atlas"], sc["mat_tex"], sc.get("true_albedo", ()))
    bmin, bmax, ba, bb, order = build_bvh(sc["verts"], sc["tris"])
    sc.update(bmin=bmin, bmax=bmax, ba=ba, bb=bb, order=order)
    return sc
