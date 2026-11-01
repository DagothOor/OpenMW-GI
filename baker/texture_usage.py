"""Which textures cover the most surface in the game: terrain (land texture
squares) and objects (mesh triangle area times the number of placed copies
and their scale), exteriors and interiors separately.  For the albedo table
(albedo_table.csv): the textures worth classifying first.

Usage:
  python texture_usage.py --cfg ".../openmw.cfg" --out usage.csv
  python texture_usage.py --data "<Data Files>" --content Morrowind.esm --archive Morrowind.bsa --out usage.csv
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prep  # noqa: E402
import scene  # noqa: E402
from game import Game, parse_openmw_cfg  # noqa: E402

LAND_SQUARE = 512.0 * 512.0   # one texture square of a land record


def shape_area(sh):
    v = np.asarray(sh["verts"], np.float64)
    t = np.asarray(sh["tris"], np.int64)
    if len(t) == 0:
        return 0.0
    a = v[t[:, 1]] - v[t[:, 0]]
    b = v[t[:, 2]] - v[t[:, 0]]
    return float(0.5 * np.linalg.norm(np.cross(a, b), axis=1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="")
    ap.add_argument("--data", action="append", default=[])
    ap.add_argument("--content", action="append", default=[])
    ap.add_argument("--archive", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cfg:
        cfg = parse_openmw_cfg(args.cfg)
        data, archives, enc = cfg["data"], cfg["fallback-archive"], cfg["encoding"]
        content = [c for c in cfg["content"] if c.lower().endswith((".esm", ".esp", ".omwaddon"))
                   and not c.lower().startswith("interiorgi")]
    else:
        data, content, archives, enc = args.data, args.content, args.archive, "win1252"
    game = Game(data, content, archives, encoding=enc)
    atlas = scene.TextureAtlas(game.vfs)
    meshes = scene.MeshCache(game.vfs, atlas)

    area = {}   # texture name -> [exterior, interior]

    def add(name, a, k):
        if not name or a <= 0.0:
            return
        area.setdefault(name.lower(), [0.0, 0.0])[k] += a

    # terrain
    for land in game.lands.values():
        vt = land.get("vtex")
        if vt is None:
            continue
        for v in np.asarray(vt).reshape(-1):
            v = int(v)
            add("_land_default.dds" if v == 0 else land["ltex"].get(v - 1, "_land_default.dds"), LAND_SQUARE, 0)
    print(f"terrain: {len(game.lands)} land records")

    # objects
    mesh_tex = {}   # mesh -> {texture: area}
    n = 0
    for k, cells in ((0, game.exteriors.values()), (1, game.cells.values())):
        for cell in cells:
            if k == 1 and "BEHAVES_LIKE_EXTERIOR" in cell.get("data", {}).get("flags", ""):
                kk = 0
            else:
                kk = k
            for ref in cell.get("references", []):
                if ref.get("deleted"):
                    continue
                base = game.records.get(ref["id"].lower())
                if base is None or base["type"] not in scene.KEEP_TYPES:
                    continue
                mesh = (base.get("mesh") or "").lower()
                if not mesh:
                    continue
                if mesh not in mesh_tex:
                    loaded = meshes.load("meshes/" + mesh)
                    rev = {i: nm for nm, i in atlas.index.items()}
                    per = {}
                    for sh in (loaded[0] if loaded else []):
                        if sh["tex"] > 0:
                            nm = rev.get(sh["tex"], "")
                            per[nm] = per.get(nm, 0.0) + shape_area(sh)
                    mesh_tex[mesh] = per
                    n += 1
                    if n % 500 == 0:
                        print(f"  {n} meshes", flush=True)
                s = float(ref.get("scale", 1.0) or 1.0)
                for nm, a in mesh_tex[mesh].items():
                    add(nm, a * s * s, kk)
    # mean brightness of every texture (as loaded, before any correction)
    rows = []
    tot = np.array([sum(v[0] for v in area.values()), sum(v[1] for v in area.values())])
    for name, (ae, ai) in area.items():
        tid = atlas.get(name)
        y = atlas.means[tid] if tid > 0 else -1.0
        rows.append((name, ae, ai, ae / max(tot[0], 1.0), ai / max(tot[1], 1.0), y))
    rows.sort(key=lambda r: -(r[3] + r[4]))
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("texture;area_exterior;area_interior;share_exterior;share_interior;mean_linear\n")
        for r in rows:
            fh.write(f"{r[0]};{r[1]:.0f};{r[2]:.0f};{r[3]:.5f};{r[4]:.5f};{r[5]:.4f}\n")
    print(f"{len(rows)} textures -> {args.out}")


if __name__ == "__main__":
    main()
