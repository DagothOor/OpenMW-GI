#!/usr/bin/env python3
"""InteriorGI: проверка установки. Запуск:
    python check_install.py --mod "E:\\...\\mods\\InteriorGI"
Печатает, что установлено, а что нет. Ничего не меняет.
"""
import argparse, glob, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--mod", required=True, help="папка мода InteriorGI")
a = ap.parse_args()
mod = a.mod
sh = os.path.join(mod, "shaders")
tex = os.path.join(mod, "textures", "interiorgi")
scr = os.path.join(mod, "scripts", "interiorgi")

def line(): print("-" * 72)

print("МОД:", mod)
line()

# 1. какие шейдеры вообще лежат
ext = sorted(glob.glob(os.path.join(sh, "igi_ext_*.omwfx")))
ints = sorted(glob.glob(os.path.join(sh, "igi_int_*.omwfx")))
other = sorted(p for p in glob.glob(os.path.join(sh, "igi_*.omwfx")) if p not in ext + ints)
print(f"экстерьерных шейдеров: {len(ext)}")
print(f"интерьерных шейдеров: {len(ints)}")
print(f"прочих (exposure и т.п.): {len(other)}")
if not ints:
    print("!! НЕТ интерьерных шейдеров: интерьеры и будут ванильными")
for p in other[:8]:
    print("   ", os.path.basename(p))
line()

# 2. скрипты и регистрация
print("скрипты в", scr)
for f in ("player.lua", "moons.lua", "moonmath.lua", "exteriors.lua"):
    print(("  есть  " if os.path.exists(os.path.join(scr, f)) else "  НЕТ   ") + f)
omws = os.path.join(mod, "InteriorGI.omwscripts")
if os.path.exists(omws):
    txt = open(omws, encoding="utf-8").read()
    print("\nsодержимое InteriorGI.omwscripts:")
    for l in txt.splitlines():
        print("   ", l)
    if "player.lua" not in txt:
        print("!! нет строки PLAYER: scripts/interiorgi/player.lua")
        print("   тогда не включаются ни шейдеры интерьеров, ни экстерьеров")
else:
    print("\n!! файла InteriorGI.omwscripts нет — скрипты не запустятся")
line()

# 3. экстерьеры: горизонтные текстуры и разметка шейдера
print(f"{'шейдер':38s} {'HORIZON':7s} {'_hor.dds':9s} {'uMoonMode':9s} {'cc ламп'}")
for p in ext:
    s = open(p, encoding="utf-8", errors="replace").read()
    name = os.path.basename(p)[:-6]
    hz = re.search(r"#define IGI_HORIZON (\d)", s)
    hz = hz.group(1) if hz else "?"
    hor = glob.glob(os.path.join(tex, name + "_hor.dds"))
    moon = "да" if "uniform_float uMoonMode {" in s else "нет"
    cc = "есть" if "contactShadow(P, N, lv" in s and "float cc = 1.0;" not in s else "ВЫКЛ"
    print(f"  {name[:36]:38s} {hz:7s} {('есть' if hor else 'НЕТ'):9s} {moon:9s} {cc}")
line()

# 4. интерьеры: не сломаны ли
if ints:
    print("интерьеры (первые 12):")
    for p in ints[:12]:
        s = open(p, encoding="utf-8", errors="replace").read()
        c = re.sub(r"//[^\n]*", "", s)
        bal = c.count("{") - c.count("}")
        flags = []
        if bal != 0: flags.append(f"скобки {bal:+d}")
        if "float shadowDepth(" not in s: flags.append("нет shadowDepth")
        if "contactShadow(" not in s: flags.append("нет contactShadow")
        if "uAmbient" not in s: flags.append("нет uAmbient")
        if not flags: flags = ["ок"]
        print(f"  {os.path.basename(p)[:40]:42s} {len(s):6d}  " + ", ".join(flags))
line()

# 5. exposure
exp = os.path.join(sh, "igi_exposure.omwfx")
if os.path.exists(exp):
    s = open(exp, encoding="utf-8").read()
    m = re.search(r"uniform_float uWhiteBalanceInterior \{\s*default = ([\d.]+)", s)
    print("exposure:", os.path.getsize(exp), "байт | uWhiteBalanceInterior =", m.group(1) if m else "?",
          "| дизеринг:", "есть" if "ign1" in s else "нет")
line()
print("готово")
