"""Which material maps the game uses: OpenMW _spec maps or glTF ORM maps.

Two places have to agree, this script changes both:
  * settings.cfg (next to openmw.cfg), [Shaders] specular map pattern:
    the engine loads <texture>_spec.dds or <texture>_orm.dds;
  * resources/shaders/lib/light/lighting_pbr.glsl of the game,
    #define IGI_SPECMAP_ORM 0/1: how the shader reads the map
    (_spec: RGB strength, alpha shininess; _orm: R occlusion, G roughness,
    B metalness).
OpenMW writes settings.cfg when it quits, so run this with the game closed.

Usage:
  python material_mode.py --cfg ".../openmw.cfg" --game ".../Morrowind" --mode spec
  python material_mode.py --cfg ".../openmw.cfg" --game ".../Morrowind" --mode orm
"""
import argparse
import os
import re
import sys

PATTERN = {"spec": "_spec", "orm": "_orm"}


def set_pattern(path, pattern):
    """Sets [Shaders] specular map pattern; keeps the rest of the file and its line ends."""
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    section, shaders_at, done = "", -1, False
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1].strip().lower()
            if section == "shaders":
                shaders_at = i
            continue
        if section == "shaders" and re.match(r"specular map pattern\s*=", s):
            lines[i] = "specular map pattern = " + pattern
            done = True
    if not done:
        if shaders_at < 0:
            lines += ["[Shaders]", "specular map pattern = " + pattern, ""]
        else:
            lines.insert(shaders_at + 1, "specular map pattern = " + pattern)
    new = nl.join(lines)
    if new != text:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(new)
    return new != text


def set_define(path, orm):
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    new, n = re.subn(r"(?m)^#define IGI_SPECMAP_ORM [01]", "#define IGI_SPECMAP_ORM " + ("1" if orm else "0"), text)
    if n != 1:
        raise SystemExit(f"{path}: line '#define IGI_SPECMAP_ORM' not found ({n}); is it the InteriorGI shader?")
    if new != text:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(new)
    return new != text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="openmw.cfg in the user's config folder (settings.cfg is next to it)")
    ap.add_argument("--game", required=True, help="game folder with openmw.exe and resources")
    ap.add_argument("--mode", required=True, choices=sorted(PATTERN))
    args = ap.parse_args()
    settings = os.path.join(os.path.dirname(os.path.abspath(args.cfg)), "settings.cfg")
    shader = os.path.join(args.game, "resources", "shaders", "lib", "light", "lighting_pbr.glsl")
    for p in (settings, shader):
        if not os.path.isfile(p):
            raise SystemExit(f"not found: {p}")
    a = set_pattern(settings, PATTERN[args.mode])
    b = set_define(shader, args.mode == "orm")
    print(f"settings.cfg: specular map pattern = {PATTERN[args.mode]}" + ("" if a else " (already)"))
    print(f"lighting_pbr.glsl: IGI_SPECMAP_ORM {1 if args.mode == 'orm' else 0}" + ("" if b else " (already)"))
    if args.mode == "orm":
        print("textures without an _orm map get no map at all (spec2orm.py makes them from _spec)")
    print("the game must be closed: it writes settings.cfg when it quits")


if __name__ == "__main__":
    sys.exit(main())
