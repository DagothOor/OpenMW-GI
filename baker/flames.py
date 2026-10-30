"""Physical brightness and colour of flames (candles, lamps, torches, fires).

Morrowind gives every light a radius and a colour chosen by eye.  For lights
that are flames the brightness can be taken from measurements instead:

  wick flame (candle, oil or grease lamp)  1 cd per flame
      a wax candle is about 1 cd (definition of the old "candle" unit,
      Wikipedia: Candela); a Palaeolithic grease lamp was measured at
      0.7 lx at 1 m = 0.7 cd (Medina-Alcaide et al. 2021, PLOS ONE)
  torch                                    3.5 cd per flame
      juniper torch, 21.94 lx at 40 cm (same paper): 21.94 * 0.4^2
  open fire (brazier, fire pit)            3.1 cd for a fire with
      flames 40-45 cm high, 19.2 lx at 40 cm (same paper); larger fires
      scaled by flame area (estimate: the paper measured one small fire)

The flames are found in the lamp's model: every particle system is one flame
and its size (extent, game units) tells the kind.  Lanterns whose model has
no particle flame (a glowing glass or paper shade) count as one wick flame.
Lights without a flame (magic, Dwemer lamps, light without a model) keep the
designer's values.

Colour: an open flame is a black body of about 1850 K (Wikipedia: Color
temperature, "candle flame").  A light whose record colour is not the usual
flame orange (blue lanterns, red candles) is a flame behind coloured glass or
paper: it keeps the record's hue.

The game's absolute scale is free (eye adaptation sets the exposure), so the
candelas are converted to the baker's units with one constant, CD_TO_UNITS,
chosen so that on average over the vanilla game the flames are as bright as
they were with the radius-based intensity: only the brightness of lamps
relative to one another changes.
"""
import numpy as np

FLAME_T = 1850.0
CD_WICK = 1.0
CD_TORCH = 3.5
CD_FIRE = 3.1
FIRE_REF_EXTENT = 30.0       # extent of a fire with 40-45 cm flames (game units)
WICK_MAX_EXTENT = 8.0
TORCH_MAX_EXTENT = 40.0

ENCLOSED = ("lantern", "streetlight", "streetlamp", "lamp", "candle", "chandelier")


def _cmf(lam):
    """CIE 1931 2-degree colour matching functions, multi-lobe Gaussian fit
    of Wyman, Sloan & Shirley 2013 (JCGT 2(2)).  lam in nm."""
    def g(x, mu, s1, s2):
        s = np.where(x < mu, s1, s2)
        return np.exp(-0.5 * ((x - mu) / s) ** 2)
    x = 1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7) - 0.065 * g(lam, 501.1, 20.4, 26.2)
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return x, y, z


def blackbody_linear_srgb(T):
    """Linear sRGB colour of a black body, luminance 1."""
    lam = np.arange(380.0, 781.0, 1.0)
    l_m = lam * 1e-9
    B = 1.0 / (l_m ** 5 * (np.exp(1.4388e-2 / (l_m * T)) - 1.0))
    x, y, z = _cmf(lam)
    X, Y, Z = (B * x).sum(), (B * y).sum(), (B * z).sum()
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = M @ np.array([X, Y, Z]) / Y
    return np.maximum(rgb, 0.0)


FLAME_RGB = blackbody_linear_srgb(FLAME_T)
LUM = np.array([0.2126, 0.7152, 0.0722])


def is_flame_orange(c):
    """Record colour (0..1, sRGB) of the usual flame orange."""
    r, g, b = c
    return r > 0.5 and r >= g >= b and 0.35 <= g / max(r, 1e-6) <= 0.85


def flame_colour(c):
    """Linear colour of luminance 1 for a flame light with record colour c."""
    if is_flame_orange(c):
        return FLAME_RGB
    lin = np.power(np.asarray(c, np.float64), 2.2)
    y = float(LUM @ lin)
    return lin / y if y > 1e-6 else FLAME_RGB


def flame_candela(mesh, flags, emitters, scale=1.0):
    """Luminous intensity (cd) of a light, None if it is not a flame.
    emitters: particle systems of the model (scene.MeshCache)."""
    m = (mesh or "").lower()
    if not m:
        return None, None
    up = (flags or "").upper()
    named = any(k in m for k in ENCLOSED)
    if "FIRE" not in up and not named:
        return None, None
    lum = [float(LUM @ np.asarray(e["inten"], np.float64)) for e in emitters]
    flames = [e for e, l in zip(emitters, lum) if lum and l >= 0.05 * max(lum)]   # smoke left out
    if not flames:
        return (CD_WICK, "lantern") if named else (None, None)
    cd = 0.0
    kind = None
    for e in flames:
        ext = float(e["extent"]) * scale
        if ext < WICK_MAX_EXTENT:
            cd += CD_WICK; kind = kind or "wick"
        elif ext < TORCH_MAX_EXTENT:
            cd += CD_TORCH; kind = "torch" if kind != "fire" else kind
        else:
            cd += CD_FIRE * (ext / FIRE_REF_EXTENT) ** 2; kind = "fire"
    return cd, kind


# calibration over the vanilla game (Morrowind + Tribunal + Bloodmoon,
# usage-weighted median of radius-based intensity / candela, OpenMW default
# light attenuation); see calibrate_flames.py.  650 = a candle of radius 128
CD_TO_UNITS = 650.0
ENABLED = True   # False: all lights keep the designer's radius and colour


def _engine_intensity(r, att):
    """Baker's radius-based intensity (baker.light_arrays) for colour 1."""
    import baker
    kc, kl, kq = baker.engine_attenuation(r, att)
    d0 = 0.5 * r
    a0 = 1.0 / (kc + kl * d0 + kq * d0 * d0)
    return d0 * d0 * a0 ** 2.2


def engine_radius(I, att):
    """Light radius at which the engine-matched intensity equals I (colour 1)."""
    lo, hi = 16.0, 65536.0
    if _engine_intensity(hi, att) < I:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _engine_intensity(mid, att) < I:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def record_overrides(records, vfs, att):
    """Light records that are flames -> (radius, (r, g, b) 0..255) so that the
    engine itself lights with the physical intensity: used in exteriors, for
    carried torches and for every light the bake does not cover.
    records: game records (by id)."""
    from scene import MeshCache, TextureAtlas
    mc = MeshCache(vfs, TextureAtlas(vfs))
    out = {}
    for key, r in records.items():
        if r.get("type") != "Light":
            continue
        d = r.get("data", {})
        up = (d.get("flags", "") or "").upper()
        if "NEGATIVE" in up:
            continue
        mesh = r.get("mesh") or ""
        if not mesh:
            continue
        try:
            loaded = mc.load("meshes/" + mesh)
        except Exception:  # noqa: BLE001
            loaded = None
        em = loaded[3] if loaded else []
        cd, _kind = flame_candela(mesh, up, em)
        if cd is None:
            continue
        c = np.array(d.get("color", [0, 0, 0])[:3], np.float64) / 255.0
        col = flame_colour(c)                 # luminance 1, linear
        top = col / max(float(col.max()), 1e-6)   # brightest channel 1
        I = cd * CD_TO_UNITS / float(LUM @ top)
        rad = engine_radius(I, att)
        rgb = tuple(int(round(255.0 * float(v) ** (1.0 / 2.2))) for v in np.clip(top, 0.0, 1.0))
        out[key] = (int(round(rad)), rgb)
    return out
