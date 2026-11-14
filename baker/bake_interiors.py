"""InteriorGI baker: bake light probes for OpenMW interior cells.

Usage (Windows example):
  python bake_interiors.py --cfg "C:/Users/me/Documents/My Games/OpenMW/openmw.cfg"
                           --out "E:/Games/Morrowind/mods/InteriorGI"
                           --cells "hlormaren*"

Then add the --out folder as a data directory in the OpenMW launcher, enable
InteriorGI.esp and InteriorGI.omwscripts, and set in settings.cfg:
  [Shaders]        clamp lighting = false
  [Post Processing] enabled = true
"""
import argparse
import fnmatch
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import baker  # noqa: E402
import prep  # noqa: E402
import scene  # noqa: E402
import writer  # noqa: E402
from game import Game, parse_openmw_cfg, find_in_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="user openmw.cfg")
    ap.add_argument("--out", required=True, help="output mod folder")
    ap.add_argument("--cells", default="*", help="cell name patterns (fnmatch, lower case), several separated by ;")
    ap.add_argument("--spacing", type=float, default=64.0, help="probe spacing in game units")
    ap.add_argument("--rays", type=int, default=192, help="rays per probe")
    ap.add_argument("--bounces", type=int, default=4)
    ap.add_argument("--data", action="append", help="override data dirs (testing)")
    ap.add_argument("--albedo-dir", action="append", default=[],
                    help="folder with albedo textures for the bake only (e.g. PBR albedo without AO); "
                         "matched by file name, wins over the game's textures")
    ap.add_argument("--albedo-suffix", default="",
                    help="name suffix of those files, e.g. _albedo for tx_wall_albedo.dds")
    ap.add_argument("--no-albedo-lift", action="store_true",
                    help="no brightness correction curve for textures that are not in the albedo table")
    ap.add_argument("--albedo-strength", type=float, default=0.6,
                    help="correction curve: texture mean -> STRENGTH * sqrt(mean) (prep.ALB_A)")
    ap.add_argument("--albedo-table", default="",
                    help="table of real albedo by texture name (albedo_table.csv); empty = none")
    ap.add_argument("--material-maps", choices=("off", "orm", "gloss"), default="off",
                    help="material maps for the diffuse reflectance: off, orm (_orm: metal), "
                         "gloss (_spec in the OpenMW format: specular reflectance)")
    ap.add_argument("--box", action="append", default=[],
                    help="only interiors whose entrance (a door, also through other interiors) is in this "
                         "rectangle of exterior cells x0,y0,x1,y1 (repeatable); --cells still applies")
    ap.add_argument("--grey", action="store_true",
                    help="debug bake: every surface grey (albedo 0.5), to compare with a grey path-traced reference")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not rebake cells whose shader already exists in --out (resume an interrupted run)")
    ap.add_argument("--designer-lights", action="store_true",
                    help="flames keep the radius-based brightness and record colour (no physical candela)")
    args = ap.parse_args()
    if args.designer_lights:
        import flames
        flames.ENABLED = False

    cfg = parse_openmw_cfg(args.cfg)
    data_dirs = args.data or cfg["data"]
    # plugins only; our own plugin is left out (it removes the flicker flags
    # and the interior sunlight the bake has to see)
    content = [c for c in cfg["content"] if c.lower().endswith((".esm", ".esp", ".omwaddon"))
               and not c.lower().startswith("interiorgi")]
    game = Game(data_dirs, content, cfg["fallback-archive"], encoding=cfg["encoding"])
    if args.albedo_dir:
        game.vfs.set_albedo_dirs(args.albedo_dir, args.albedo_suffix)
        print(f"{len(game.vfs.albedo)} albedo textures from {args.albedo_dir}")
    prep.configure(lift=not args.no_albedo_lift, strength=args.albedo_strength, table=args.albedo_table or "")
    scene.MATERIAL_MODE = args.material_maps
    print(f"albedo: curve {'off' if args.no_albedo_lift else 'strength %.2f' % args.albedo_strength}, "
          f"table {len(prep.TABLE)} rows, material maps {args.material_maps}")
    att = baker.attenuation_from_fallback(cfg["fallback"])

    os.makedirs(args.out, exist_ok=True)
    patterns = [p.strip() for p in args.cells.lower().split(";") if p.strip()]
    cells = [c for c in game.interior_cells()
             if any(fnmatch.fnmatch(c["name"].lower(), p) for p in patterns)]
    if args.box:
        import area
        boxes = [tuple(int(v) for v in b.replace(" ", "").split(",")) for b in args.box]
        links = area.interior_links(*area.doors_of_game(game))
        cells = [c for c in cells if area.in_boxes(links.get(c["name"].lower(), ()), boxes)]
        print(f"area {' '.join(args.box)}: interiors entered from these exterior cells")
    print(f"{len(cells)} interior cells to bake")
    mapping = {}
    baked_cells = []
    t_start = time.time()
    for n, c in enumerate(cells):
        t0 = time.time()
        print(f"[{n + 1}/{len(cells)}] {c['name']}", flush=True)
        if args.skip_existing and writer.is_current(
                os.path.join(args.out, "shaders", writer.shader_name(c["name"]) + ".omwfx")):
            mapping[c["name"]] = writer.shader_name(c["name"])
            baked_cells.append(c)
            print("  already baked")
            continue
        try:
            sc = scene.build_cell(c, game.records, game.vfs)
        except Exception as e:  # noqa: BLE001
            print(f"  failed to load: {e}")
            continue
        if len(sc["tris"]) == 0:
            print("  no geometry, skipped")
            continue
        prep.prepare(sc)
        if args.grey:
            baker.make_grey(sc)
            print("  debug bake: all surfaces grey")
        sc["light_pos"], sc["light_int"], sc["light_lum"] = baker.light_arrays(sc["lights"], att)
        sc["light_pp"], sc["light_ecol"], sc["light_ek"], sc["light_erad"] = \
            baker.engine_light_arrays(sc["lights"], att)
        res = baker.bake(sc, spacing=args.spacing, nrays=args.rays, bounces=args.bounces)
        mapping[c["name"]] = writer.write_cell(args.out, c["name"], res, sc["lights"], sc["light_int"], grey=args.grey)
        baked_cells.append(c)
        writer.write_cells(args.out, {c["name"]: mapping[c["name"]]})   # usable at once, even if the run stops
        el = time.time() - t_start
        print(f"  done in {time.time() - t0:.1f}s, total {el / 60:.0f} min, "
              f"left about {el / (n + 1) * (len(cells) - n - 1) / 60:.0f} min", flush=True)

    full = writer.write_lua(args.out, mapping, game.records, cells=game.interior_cells())
    # the ESP covers every baked cell, of this run and of earlier ones
    baked_cells = [c for c in game.interior_cells() if c["name"].lower() in full]
    masters = []
    for fi, name in enumerate(content):
        p = find_in_data(name, data_dirs)
        if p and name.lower().endswith((".esm", ".esp", ".omwaddon")):
            masters.append((name, os.path.getsize(p), fi))
    import flames
    fo = flames.record_overrides(game.records, game.vfs, att) if flames.ENABLED else {}
    print(f"{len(fo)} flame lights set to physical brightness")
    writer.write_esp(args.out, baked_cells, masters, records=game.records, encoding=cfg["encoding"],
                     flames_over=fo)
    print(f"wrote {len(mapping)} cells to {args.out}")


if __name__ == "__main__":
    main()
