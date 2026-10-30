"""Computes flames.CD_TO_UNITS from the vanilla game (run once, by hand)."""
import collections
import sys

import numpy as np

sys.path.insert(0, "es3lib")
import baker  # noqa: E402
import flames  # noqa: E402
from scene import MeshCache, TextureAtlas  # noqa: E402
from tes3 import read_plugin  # noqa: E402
from vfs import VFS  # noqa: E402

D = sys.argv[1]
recs = []
for f in ["Morrowind.esm", "Tribunal.esm", "Bloodmoon.esm"]:
    recs += read_plugin(D + "/" + f)[1]
lights = {r["id"].lower(): r for r in recs if r.get("type") == "Light"}
use = collections.Counter()
for c in recs:
    if c.get("type") == "Cell":
        for ref in c.get("references", []):
            use[ref["id"].lower()] += 1
vfs = VFS([D], [D + "/Morrowind.bsa"])
mc = MeshCache(vfs, TextureAtlas(vfs))
att = dict(use_constant=0, constant=0, use_linear=1, linear=3.0, linear_method=1, linear_mult=1.0,
           use_quadratic=0, quadratic=16.0, quadratic_method=2, quadratic_mult=1.0, out_quad_in_lin=0)
ratios, weights, rows = [], [], []
for k, L in lights.items():
    d = L.get("data", {})
    mesh = L.get("mesh") or ""
    em = []
    if mesh:
        try:
            r = mc.load("meshes/" + mesh)
            em = r[3] if r else []
        except Exception:  # noqa: BLE001
            em = []
    cd, kind = flames.flame_candela(mesh, d.get("flags", ""), em)
    if cd is None or use[k] == 0:
        continue
    c = np.array(d.get("color", [0, 0, 0])[:3], float) / 255.0
    _, I, lum = baker.light_arrays([dict(pos=np.zeros(3), color=c, radius=max(float(d.get("radius", 0)), 16.0))], att)
    if lum[0] <= 0:
        continue
    ratios.append(lum[0] / cd); weights.append(use[k])
    rows.append((use[k], L["id"], kind, round(cd, 2), d.get("radius"), round(float(lum[0]), 1)))
o = np.argsort(ratios)
cw = np.cumsum(np.array(weights)[o])
med = np.array(ratios)[o][np.searchsorted(cw, cw[-1] / 2)]
for r in sorted(rows, reverse=True)[:40]:
    print(*r, sep=" | ")
print("lights:", len(rows), "CD_TO_UNITS =", med)
