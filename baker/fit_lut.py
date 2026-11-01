"""Colour grade LUTs (17^3, display sRGB -> display sRGB) for igi_exposure,
fitted from pairs of screenshots: our frame and a graded reference of the
same view.

The grade is found by matching the DISTRIBUTION of colours (iterative
distribution transfer, Pitie, Kokaram & Dahyot 2007: repeated 1D histogram
matching along random rotations of the colour space), not by fitting
pixel to pixel.  The references are not pixel aligned with our frames;
a pixel-to-pixel fit has to blur both images and then underestimates the
slope of the tone curve (regression dilution), which is what lowered the
contrast of the first LUTs.  Matching distributions needs no alignment and
keeps the reference's contrast.

Colours that do not occur in the pairs get no change (identity), the
change fades in with the density of data around them.

A pair can only be used when the reference changes the GRADE of the same
lighting.  If the reference relights the scene (different bounce, shadows,
exposure of parts of the image), the LUT copies that relighting into every
scene of that condition.  The Caldera day reference is such a case, so the
day LUT is identity until a proper day reference exists.

Usage: python fit_lut.py <refs folder> [--out luts] [--preview folder]
Pairs in the folder: <name>.jpg and <name>_ref*.jpg; the group of a pair
(day/evening/night/interior) is taken from its name (see GROUPS).
"""
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

N = 17
GROUPS = {   # file name prefix -> (group, weight)
    "1exposureextevening": ("evening", 1.0),
    "2exposureextevening": ("evening", 0.5),   # reference maybe with fog
    "5exposureextevening": ("evening", 1.0),
    # Not used (01.11): with a single pair, matching the distribution forces
    # that one scene's palette on every scene of the condition - the interior
    # pair (candle-lit, all orange) turned every interior orange.  A condition
    # needs several pairs of different scenes.
    # "6exposureextnight": ("night", 1.0),
    "3exposureint": ("interior", 1.0),   # tone + white balance only (TONE_ONLY)
    # "4indirectlightprobes": the reference relights the scene, not used
}
CONDITIONS = ("day", "evening", "night", "interior")
# Conditions fitted as one white balance only, no tone curve and no full
# colour transfer.  With a single reference scene the full transfer forces
# that scene's palette on every scene (the candle-lit room made every
# interior orange).  The tone curve matched on the luminance distribution
# (01.11) came out as a flat S: the interior pair differs by one constant
# brightness step (+2.0 EV from the 10th to the 99th percentile, log mean
# +1.98 EV, contrast the same), but our frame ends at 0.3 linear, so every
# brighter input was mapped onto the reference's top: the mid tones and
# highlights were squeezed and the shadows lifted twice as much - lamp
# shadows disappeared.  A constant step is exposure, not a grade: it goes to
# the eye adaptation's key (exposure.omwfx uKeyInterior), printed below.
TONE_ONLY = {"interior"}
LUMW = np.array([0.2126, 0.7152, 0.0722])


def fit_tone(pairs, bins=1024):
    """Per-channel gains (mean colour of the mid tones, at equal luminance);
    the brightness difference is measured and printed (exposure, not LUT)."""
    ys, yr, gs = [], [], []
    for s, r, w in pairs:
        a = load(s) ** 2.2
        b = load(r) ** 2.2
        la, lb = a @ LUMW, b @ LUMW
        ys.append(la); yr.append(lb)
        ma = (la > np.quantile(la, 0.3)) & (la < np.quantile(la, 0.9))
        mb = (lb > np.quantile(lb, 0.3)) & (lb < np.quantile(lb, 0.9))
        ca = a[ma].mean(0) / max(la[ma].mean(), 1e-6)
        cb = b[mb].mean(0) / max(lb[mb].mean(), 1e-6)
        gs.append(cb / ca)
    ya, yb = np.concatenate(ys), np.concatenate(yr)
    q = np.linspace(0.0, 1.0, bins)
    xa = np.log2(np.maximum(np.quantile(ya, q), 1e-6))
    xb = np.log2(np.maximum(np.quantile(yb, q), 1e-6))
    g = np.mean(gs, 0)
    g = g / (g @ LUMW)          # gains keep the luminance
    # brightness difference of the pair, per percentile (10..99): constant =
    # pure exposure; it is reported, not built into the LUT
    qq = np.linspace(0.1, 0.99, 90)
    ev = np.log2(np.maximum(np.quantile(yb, qq), 1e-6) / np.maximum(np.quantile(ya, qq), 1e-6))
    print(f"  brightness ref/ours: {np.median(ev):+.2f} EV (percentiles 10..99: {ev.min():+.2f} .. {ev.max():+.2f})"
          f" -> exposure key x{2.0 ** np.median(ev):.2f}")
    I = lattice()
    lin = I ** 2.2
    Y = np.maximum(lin @ LUMW, 1e-6)
    Yn = Y   # no tone curve (see TONE_ONLY)
    out = lin * g[None, :]
    # what exceeds 1 loses saturation towards white instead of shifting hue
    m = out.max(1)
    over = m > 1.0
    out[over] = Yn[over, None] + (out[over] - Yn[over, None]) * ((1.0 - Yn[over]) / np.maximum(m[over] - Yn[over], 1e-6))[:, None]
    out = np.clip(out, 0.0, 1.0) ** (1.0 / 2.2)
    out[Y <= 1e-6] = 0.0
    return out.reshape(N, N, N, 3), (xa, xb, g)


def load(path, w=640):
    im = Image.open(path).convert("RGB")
    h = int(round(im.height * w / im.width))
    a = np.asarray(im.resize((w, h), Image.BOX), np.float64) / 255.0
    m = np.ones(a.shape[:2], bool)
    H, W = m.shape
    m[int(H * 0.9):, :int(W * 0.12)] = False    # HUD bars
    m[int(H * 0.88):, int(W * 0.93):] = False   # minimap
    return a[m]


def idt(src, ref, iters=40, bins=512, seed=1):
    """Iterative distribution transfer.  Returns the list of steps
    (rotation, source quantiles, reference quantiles)."""
    rng = np.random.default_rng(seed)
    x = src.copy()
    steps = []
    q = np.linspace(0.0, 1.0, bins)
    for _ in range(iters):
        R, _r = np.linalg.qr(rng.normal(size=(3, 3)))
        px = x @ R
        pr = ref @ R
        xs = np.quantile(px, q, axis=0)
        ys = np.quantile(pr, q, axis=0)
        new = np.empty_like(px)
        for k in range(3):
            new[:, k] = np.interp(px[:, k], xs[:, k], ys[:, k])
        x = x + (new - px) @ R.T
        steps.append((R, xs, ys))
    return steps


def apply_steps(steps, c):
    c = c.copy()
    for R, xs, ys in steps:
        p = c @ R
        new = np.empty_like(p)
        for k in range(3):
            new[:, k] = np.interp(p[:, k], xs[:, k], ys[:, k])
        c = c + (new - p) @ R.T
    return c


def lattice():
    g = np.linspace(0.0, 1.0, N)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def density(samples, weights):
    h = np.zeros((N, N, N))
    idx = np.clip(np.rint(samples * (N - 1)).astype(int), 0, N - 1)
    np.add.at(h, (idx[:, 0], idx[:, 1], idx[:, 2]), weights)
    for _ in range(2):   # spread to neighbours: a colour near data is still known
        P = np.pad(h, 1, mode="edge")
        h = (2 * h + P[2:, 1:-1, 1:-1] + P[:-2, 1:-1, 1:-1] + P[1:-1, 2:, 1:-1] + P[1:-1, :-2, 1:-1]
             + P[1:-1, 1:-1, 2:] + P[1:-1, 1:-1, :-2]) / 8.0
    return h


def fit(pairs, max_samples=200000, seed=1):
    """pairs: list of (src path, ref path, weight).  Returns lut (N,N,N,3)."""
    rng = np.random.default_rng(seed)
    S, Rf, W = [], [], []
    for s, r, w in pairs:
        a, b = load(s), load(r)
        n = int(min(len(a), len(b), max_samples) * w)
        S.append(a[rng.choice(len(a), n, replace=False)])
        Rf.append(b[rng.choice(len(b), n, replace=False)])
        W.append(np.full(n, 1.0))
    S, Rf, W = np.concatenate(S), np.concatenate(Rf), np.concatenate(W)
    steps = idt(S, Rf)
    I = lattice()
    T = np.clip(apply_steps(steps, I), 0.0, 1.0)
    h = density(S, W).reshape(-1)
    conf = h / (h + 0.002 * len(S) / N ** 3 * 8)   # ~half where data is 1/4 of the average cell
    lut = I + conf[:, None] * (T - I)
    return lut.reshape(N, N, N, 3), steps


def apply_lut(lut, a):
    g = a * (N - 1)
    i0 = np.clip(np.floor(g).astype(int), 0, N - 2)
    f = g - i0
    out = np.zeros_like(a)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1])
                     * (f[..., 2] if dz else 1 - f[..., 2]))
                out += w[..., None] * lut[i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz]
    return out


def write_lut(path, lut):
    import writer
    vol = np.zeros((N, N, N, 4), np.uint8)
    vol[..., :3] = np.clip(np.rint(lut.transpose(2, 1, 0, 3) * 255.0), 0, 255)
    vol[..., 3] = 255
    writer.write_dds_volume_rgba8(path, vol)


def find_pairs(folder):
    out = {c: [] for c in CONDITIONS}
    for prefix, (group, w) in GROUPS.items():
        src = [f for f in glob.glob(os.path.join(folder, prefix + "*")) if "_ref" not in f]
        ref = [f for f in glob.glob(os.path.join(folder, prefix + "*")) if "_ref" in f]
        if src and ref:
            out[group].append((src[0], ref[0], w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("refs")
    ap.add_argument("--out", default=os.path.join(HERE, "luts"))
    ap.add_argument("--preview", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pairs = find_pairs(args.refs)
    for cond in CONDITIONS:
        if pairs[cond] and cond in TONE_ONLY:
            lut, (xa, xb, g) = fit_tone(pairs[cond])
            print(cond, "white balance only, gains", np.round(g, 3))
        elif pairs[cond]:
            lut, _ = fit(pairs[cond])
        else:
            lut = lattice().reshape(N, N, N, 3)   # no valid reference: no change
        write_lut(os.path.join(args.out, f"igi_lut_{cond}.dds"), lut)
        print(cond, "pairs:", len(pairs[cond]))
        for s, r, _w in pairs[cond]:
            a = np.asarray(Image.open(s).convert("RGB"), np.float64) / 255.0
            g = apply_lut(lut, a)
            b = np.asarray(Image.open(r).convert("RGB").resize((a.shape[1], a.shape[0])), np.float64) / 255.0
            L = lambda x: (x ** 2.2) @ [0.2126, 0.7152, 0.0722]
            def st(x):
                y = L(x)
                return f"mean {y.mean():.3f} p5 {np.percentile(y, 5):.4f} p95 {np.percentile(y, 95):.3f} rgb {np.round(x.reshape(-1, 3).mean(0), 3)}"
            print("  ", os.path.basename(s))
            print("     ours  ", st(a)); print("     graded", st(g)); print("     ref   ", st(b))
            if args.preview:
                os.makedirs(args.preview, exist_ok=True)
                h = 360
                ims = [Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)) for x in (a, g, b)]
                ims = [x.resize((int(x.width * h / x.height), h)) for x in ims]
                c = Image.new("RGB", (sum(x.width for x in ims), h))
                x0 = 0
                for x in ims:
                    c.paste(x, (x0, 0)); x0 += x.width
                c.save(os.path.join(args.preview, os.path.basename(s)))


if __name__ == "__main__":
    main()
