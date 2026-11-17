"""Rebuilds every baked InteriorGI shader from the current templates.

A baked shader is the template with the bake's numbers filled in (grid
origin and size, lamp list, texture names).  The numbers are read back from
the installed shader, the shader is written again from the template.  Unlike
patching parts of a file this cannot leave half-old, half-new code behind,
and it does not matter what earlier patches did to the file, as long as the
numbers are still in it.

Shaders whose numbers are gone (placeholders like @ORIGIN@ left in the file)
cannot be rebuilt: the region has to be baked again.  They are listed.

Also writes again: igi_exposure, igi_flicker, igi_ext_sky (no baked data)
and the lists cells.lua / exteriors.lua from the shaders that are there.

Usage: python rebuild_shaders.py --out ".../mods/InteriorGI" [--dry-run]
"""
import argparse
import glob
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import writer  # noqa: E402
import far  # noqa: E402

PH = re.compile(r"@[A-Z_]+@")


def grab(s, pattern, flags=0):
    m = re.search(pattern, s, flags)
    return m.group(1) if m else None


def samplers(s):
    """sampler blocks of the file, in order"""
    out = []
    for m in re.finditer(r"^sampler_(?:2d|3d) \w+ \{.*?^\}\n", s, re.S | re.M):
        out.append(m.group(0))
    return out


def ints_or_none(**kw):
    missing = [k for k, v in kw.items() if v is None or PH.search(v or "")]
    return missing


def rebuild_interior(s):
    v = dict(
        CELL=grab(s, r'description = "Baked physical interior lighting: (.*)";'),
        RT=grab(s, r"render_target (RT_\w+)"),
        ORIGIN=grab(s, r"const vec3 GRID_ORIGIN = (.*?);"),
        SPACING=grab(s, r"const float GRID_SPACING = (.*?);"),
        DIMS=grab(s, r"const vec3 GRID_DIMS = (.*?);"),
        BDIMS=grab(s, r"const vec3 BRICK_DIMS = (.*?);"),
        ADIMS=grab(s, r"const vec3 ATLAS_DIMS = (.*?);"),
        BRICK=grab(s, r"const float BRICK = (.*?);"),
        NLAMP=grab(s, r"const int NLAMP = (\d+);"),
        LAMP_POS=grab(s, r"const vec4 LAMP_POS\[NLAMP\] = vec4\[NLAMP\]\((.*?)\);\s*\n", re.S),
        LAMP_COL=grab(s, r"const vec4 LAMP_COL\[NLAMP\] = vec4\[NLAMP\]\((.*?)\);\s*\n", re.S),
        SH_RES=grab(s, r"const float SH_RES = (.*?);"),
        SH_COLS=grab(s, r"const float SH_COLS = (.*?);"),
        SH_ATLAS=grab(s, r"const vec2 SH_ATLAS = (.*?);"),
        NFLICK=grab(s, r"const int NFLICK = (\d+);"),
        FLICK=grab(s, r"const vec4 FLICK\[NFLICK\] = vec4\[NFLICK\]\((.*?)\);\s*\n", re.S),
        LSIZE=grab(s, r"const float LSIZE\[NFLICK\] = float\[NFLICK\]\((.*?)\);\s*\n", re.S),
    )
    missing = ints_or_none(**v)
    smp = samplers(s)
    if not smp:
        missing.append("samplers")
    if missing:
        return None, missing
    t = writer.expand_ext(writer.SHADER_TEMPLATE, v["RT"] + "_cm").replace("@FLICKPASS@", writer.FLICKER_PASS)
    t = t.replace("@SAMPLERS@", "\n".join(x.rstrip("\n") + "\n" for x in smp))
    t = t.replace("@CELL@", v["CELL"])
    for k in ("ORIGIN", "SPACING", "DIMS", "BDIMS", "ADIMS", "BRICK", "NLAMP", "LAMP_POS", "LAMP_COL",
              "SH_RES", "SH_COLS", "SH_ATLAS", "NFLICK", "FLICK", "LSIZE"):
        t = t.replace("@" + k + "@", v[k])
    # columns of the deep shadow atlas (bakes before it: no igiDeep, 1)
    dc = re.search(r"const float DEEP_COLS = ([0-9.]+);", s)
    t = t.replace("@DEEP_COLS@", dc.group(1) if dc else "1.0")
    t = t.replace("@RT@", v["RT"])
    t = writer.set_share(t)
    t = writer.set_terrain(t, None)   # interiors: no terrain sun map
    t = writer.mark_grey(t, writer.GREY_MARK in s)
    return t, []


def rebuild_exterior(s, name):
    v = dict(
        REGION=grab(s, r'description = "Baked exterior lighting \(sky visibility and bounces\): (.*)";'),
        ORIGIN=grab(s, r"const vec3 GRID_ORIGIN = (.*?);"),
        SPACING=grab(s, r"const float GRID_SPACING = (.*?);"),
        DIMS=grab(s, r"const vec3 GRID_DIMS = (.*?);"),
        BDIMS=grab(s, r"const vec3 BRICK_DIMS = (.*?);"),
        ADIMS=grab(s, r"const vec3 ATLAS_DIMS = (.*?);"),
        BRICK=grab(s, r"const float BRICK = (.*?);"),
        NSUN=grab(s, r"const float NSUN = (.*?);"),
        MATCHSUN=grab(s, r"const bool MATCH_SUN = (\w+);"),
        GLOBAL=grab(s, r"const bool GLOBAL = (\w+);"),
        HORIZON=grab(s, r"#define IGI_HORIZON (\w+)"),
        HORIGIN=grab(s, r"const vec3 HOR_ORIGIN = (.*?);"),
        HSPACING=grab(s, r"const float HOR_SPACING = (.*?);"),
        HDIMS=grab(s, r"const vec3 HOR_DIMS = (.*?);"),
        HBDIMS=grab(s, r"const vec3 HOR_BDIMS = (.*?);"),
        HADIMS=grab(s, r"const vec3 HOR_ADIMS = (.*?);"),
    )
    missing = ints_or_none(**v)
    smp = samplers(s)
    if not smp:
        missing.append("samplers")
    if missing:
        return None, missing
    K = int(round(float(v["NSUN"])))
    ovc = grab(s, r"#define IGI_OVERCAST (\w+)") == "1"   # bakes since 17.11
    ND = writer.ext_nd(K, ovc)
    comps = "xyzw"
    fetch = "\n".join(f"        if (k == {k}) return omw_Texture3D(igiTex{4 + k}, t);" for k in range(K))
    dfetch = "\n".join(f"        if (k == {k}) return omw_Texture3D(igiTex{4 + K + k // 4}, t).{comps[k % 4]};"
                       for k in range(K))
    t = writer.expand_ext(writer.EXT_TEMPLATE, f"RT_{name}_cm")
    t = t.replace("@SAMPLERS@", "\n".join(x.rstrip("\n") + "\n" for x in smp))
    t = t.replace("@SUNFETCH@", fetch).replace("@DSUNFETCH@", dfetch)
    t = t.replace("@POFFTEX@", f"igiTex{4 + K + ND}")
    # bakes since 01.11 have the end-of-arc bounce colours after the offsets
    ntex = len(re.findall(r"^sampler_3d igiTex\d+ ", "".join(smp), re.M))
    t = t.replace("@SUNCOLFETCH@", writer.sun_colour_fetch(K, 4 + K + ND + 1 if ntex > 4 + K + ND + 1 else None))
    t = writer.set_overcast(t, K, ovc)
    t = t.replace("@REGION@", v["REGION"]).replace("@VERSION@", writer.MODEL_VERSION)
    for k in ("ORIGIN", "SPACING", "DIMS", "BDIMS", "ADIMS", "BRICK", "NSUN", "MATCHSUN", "GLOBAL",
              "HORIZON", "HORIGIN", "HSPACING", "HDIMS", "HBDIMS", "HADIMS"):
        t = t.replace("@" + k + "@", v[k])
    t = t.replace("@HNSTEP@", "31.0")
    # horizon format: shaders from before the distance format have no line, bits
    t = t.replace("@HSDF@", grab(s, r"#define IGI_HOR_SDF (\w+)") or "0")
    # the terrain horizon map: kept as the file has it (main() sets it by the mod folder)
    t = writer.set_terrain(t, writer.terrain_consts(s))
    return t, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="mod folder")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sh_dir = os.path.join(args.out, "shaders")
    done, failed, same = 0, [], 0
    terrain = writer.terrain_info(args.out)   # terrain sun map (terrain_bake.py)
    if not args.dry_run:
        k = writer.update_ambient(args.out)
        if k > 0:
            print(f"InteriorGI.esp: grey carrier ambient set for {k} cells (their own colours -> ambient.lua)")
        elif k < 0:
            print(f"InteriorGI.esp: designer ambient restored for {-k} cells")
    for p in sorted(glob.glob(os.path.join(sh_dir, "igi_*.omwfx"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name in ("igi_exposure", "igi_flicker", "igi_ext_sky") or name.endswith("_backup"):
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            s = f.read()
        if "Baked physical interior lighting:" in s or "LAMP_POS" in s:
            t, missing = rebuild_interior(s)
        elif name.startswith("igi_ext_"):
            t, missing = rebuild_exterior(writer.set_terrain(s, terrain), name)
        else:
            continue
        if t is None:
            failed.append((name, missing))
            continue
        left = sorted(set(PH.findall(t)))
        if left:
            failed.append((name, ["template placeholders not filled: " + " ".join(left)]))
            continue
        if t == s:
            same += 1
            continue
        if not args.dry_run:
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(t)
        done += 1
    if not args.dry_run:
        writer.write_flicker_shader(args.out)
        writer.write_exterior_default(args.out)
        with open(os.path.join(sh_dir, "igi_exposure.omwfx"), "w", encoding="utf-8", newline="\n") as f:
            f.write(writer.exposure_text())
        writer.write_smaa(args.out)
        writer.write_scripts(args.out)
        writer.copy_l10n(args.out)
        far.build(args.out)
        full = writer.write_cells(args.out, {})
        import bake_exteriors
        bake_exteriors.write_registry(args.out)
        print(f"{len(full)} interior cells listed")
    print(f"rebuilt {done}, already current {same}, could not rebuild {len(failed)}")
    for n, m in failed:
        print(f"  {n}: missing {', '.join(m)} -> bake this region/cell again")


if __name__ == "__main__":
    main()
