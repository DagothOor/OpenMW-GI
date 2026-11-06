"""InteriorGI baker, exteriors: sky visibility and bounced light of sky and
sun for a block of exterior cells (a town).

Usage:
  python bake_exteriors.py --cfg ".../openmw.cfg" --out ".../mods/InteriorGI" --region Balmora

--region takes the name of exterior cells: the rectangle around all cells with
that name forms the block (--pad N widens it by N cells); --box x0,y0,x1,y1
bakes a rectangle of cells; --grid x,y adds single cells.  Several regions: repeat the option.
The cells around the block are loaded too (they cast shadows and reflect light).
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import ext_baker  # noqa: E402
import horizon  # noqa: E402
import prep  # noqa: E402
import scene  # noqa: E402
import writer  # noqa: E402
import far  # noqa: E402
from game import Game, parse_openmw_cfg  # noqa: E402


def read_match_sun(cfg_path):
    """[Shaders] match sunlight to sun from settings.cfg next to openmw.cfg (default true)."""
    p = os.path.join(os.path.dirname(cfg_path), "settings.cfg")
    section = ""
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s.startswith("["):
                    section = s.strip("[]").strip().lower()
                elif section == "shaders" and "=" in s and not s.startswith("#"):
                    k, v = s.split("=", 1)
                    if k.strip().lower() == "match sunlight to sun":
                        return v.strip().lower() == "true"
    except OSError:
        pass
    return True


def write_registry(out_dir, entry=None):
    """exteriors.json keeps all baked regions; exteriors.lua is made from it."""
    sdir = os.path.join(out_dir, "scripts", "interiorgi")
    os.makedirs(sdir, exist_ok=True)
    reg_path = os.path.join(out_dir, "exteriors.json")
    reg = {}
    if os.path.exists(reg_path):
        with open(reg_path, encoding="utf-8") as f:
            reg = json.load(f)
    if entry is not None:
        # The newest bake wins: earlier regions lying wholly inside it are
        # dropped from the list (their files stay), and it goes first, since
        # player.lua takes the first region that contains the player.
        x0, y0, x1, y1 = entry["bounds"]
        inside = lambda b: b[0] >= x0 - 1 and b[1] >= y0 - 1 and b[2] <= x1 + 1 and b[3] <= y1 + 1  # noqa: E731
        reg = {k: e for k, e in reg.items() if k != entry["region"] and not inside(e["bounds"])}
        reg = {entry["region"]: entry, **reg}
    # regions whose shader is gone (deleted, or baked into another folder)
    reg = {k: e for k, e in reg.items()
           if os.path.exists(os.path.join(out_dir, "shaders", e["shader"] + ".omwfx"))}
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1)
    lines = ["-- generated: baked exterior regions { shader, x0, y0, x1, y1 }", "return {"]
    for e in reg.values():
        x0, y0, x1, y1 = e["bounds"]
        lines.append(f'    {{ "{e["shader"]}", {x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f} }},')
    lines.append("}")
    with open(os.path.join(sdir, "exteriors.lua"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    # keep the scripts and the eye adaptation current
    writer.write_scripts(out_dir)
    os.makedirs(os.path.join(out_dir, "shaders"), exist_ok=True)
    with open(os.path.join(out_dir, "shaders", "igi_exposure.omwfx"), "w", encoding="utf-8", newline="\n") as f:
        f.write(writer.exposure_text())
    writer.write_smaa(out_dir)
    writer.write_exterior_default(out_dir)
    writer.copy_l10n(out_dir)
    far.build(out_dir)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="user openmw.cfg")
    ap.add_argument("--out", required=True, help="output mod folder")
    ap.add_argument("--region", action="append", default=[], help="exterior cell name, e.g. Balmora")
    ap.add_argument("--grid", action="append", default=[], help="extra cell x,y")
    ap.add_argument("--box", action="append", default=[], help="rectangle of cells x0,y0,x1,y1 (repeatable)")
    ap.add_argument("--pad", type=int, default=0, help="cells added around a --region")
    ap.add_argument("--spacing", type=float, default=128.0, help="probe spacing in game units")
    ap.add_argument("--rays", type=int, default=128, help="rays per probe")
    ap.add_argument("--bounces", type=int, default=3)
    ap.add_argument("--suns", type=int, default=9, help="sun positions along the sun arc")
    ap.add_argument("--horizon-spacing", type=float, default=32.0,
                    help="baked sun shadows (horizon maps): grid spacing in game units, 0 = none")
    ap.add_argument("--horizon-format", choices=("moments", "sdf", "bits"), default="moments",
                    help="horizon maps: moments = up to 4 moments of sunrise/sunset behind things per point "
                         "(4 bytes, straight edges moving smoothly); sdf = distance to the shadow edge, 4 bits per "
                         "sun position; bits = one bit per sun position (oldest format)")
    ap.add_argument("--albedo-dir", action="append", default=[])
    ap.add_argument("--albedo-suffix", default="")
    ap.add_argument("--no-albedo-lift", action="store_true",
                    help="no brightness correction curve for textures that are not in the albedo table")
    ap.add_argument("--albedo-strength", type=float, default=0.6,
                    help="correction curve: texture mean -> STRENGTH * sqrt(mean) (prep.ALB_A)")
    ap.add_argument("--albedo-table", default="",
                    help="table of real albedo by texture name (albedo_table.csv); empty = none")
    ap.add_argument("--material-maps", choices=("off", "orm", "gloss"), default="off",
                    help="material maps for the diffuse reflectance: off, orm (_orm: metal), "
                         "gloss (_spec in the OpenMW format: specular reflectance)")
    args = ap.parse_args()

    cfg = parse_openmw_cfg(args.cfg)
    content = [c for c in cfg["content"] if c.lower().endswith((".esm", ".esp", ".omwaddon"))
               and not c.lower().startswith("interiorgi")]
    game = Game(cfg["data"], content, cfg["fallback-archive"], encoding=cfg["encoding"])
    if args.albedo_dir:
        game.vfs.set_albedo_dirs(args.albedo_dir, args.albedo_suffix)
    prep.configure(lift=not args.no_albedo_lift, strength=args.albedo_strength, table=args.albedo_table or "")
    scene.MATERIAL_MODE = args.material_maps
    print(f"albedo: curve {'off' if args.no_albedo_lift else 'strength %.2f' % args.albedo_strength}, "
          f"table {len(prep.TABLE)} rows, material maps {args.material_maps}")
    match_sun = read_match_sun(args.cfg)
    print(f"match sunlight to sun: {match_sun}")

    jobs = []
    for name in args.region:
        named = [k for k, c in game.exteriors.items() if c.get("name", "").lower() == name.lower()]
        if not named:
            print(f"no exterior cells named {name!r}")
            continue
        # the whole rectangle around the named cells (a town also has
        # unnamed cells between them: water, streets), widened by --pad cells
        x0 = min(g[0] for g in named) - args.pad; x1 = max(g[0] for g in named) + args.pad
        y0 = min(g[1] for g in named) - args.pad; y1 = max(g[1] for g in named) + args.pad
        grids = sorted(g for g in set(game.exteriors) | set(game.lands)
                       if x0 <= g[0] <= x1 and y0 <= g[1] <= y1)
        jobs.append((name, grids))
    for b in args.box:
        bx0, by0, bx1, by1 = (int(v) for v in b.split(","))
        grids = sorted((x, y) for x in range(min(bx0, bx1), max(bx0, bx1) + 1)
                       for y in range(min(by0, by1), max(by0, by1) + 1))
        jobs.append((f"box {bx0},{by0},{bx1},{by1}", grids))
    if args.grid:
        grids = [tuple(int(v) for v in g.split(",")) for g in args.grid]
        jobs.append(("cells " + " ".join(f"{x},{y}" for x, y in grids), grids))

    for name, grids in jobs:
        t0 = time.time()
        print(f"[{name}] cells {grids}", flush=True)
        sc = scene.build_exterior(game, grids, ring=1)
        prep.prepare(sc)
        print(f"  scene ready ({time.time() - t0:.0f}s)", flush=True)
        res = ext_baker.bake_exterior(sc, game.lands, grids, spacing=args.spacing, nrays=args.rays,
                                      bounces=args.bounces, K=args.suns, match_sun=match_sun)
        hres = None
        if args.horizon_spacing > 0:
            gx = [g[0] for g in grids]; gy = [g[1] for g in grids]
            lo = np.array([min(gx) * ext_baker.CELL, min(gy) * ext_baker.CELL])
            hi = np.array([(max(gx) + 1) * ext_baker.CELL, (max(gy) + 1) * ext_baker.CELL])
            hres = horizon.bake_horizon(sc, game.lands, lo, hi, h=args.horizon_spacing, match_sun=match_sun,
                                        sdf=args.horizon_format == "sdf",
                                        moments=args.horizon_format == "moments")
        shader, bounds = writer.write_exterior(args.out, name, res, match_sun, hres=hres)
        write_registry(args.out, dict(region=name, shader=shader, bounds=bounds))
        print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
