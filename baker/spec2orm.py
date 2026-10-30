"""Makes ORM maps (glTF layout: R occlusion, G perceptual roughness,
B metalness) for every texture that has an OpenMW _spec map but no _orm map,
so that the game can use one map format everywhere
([Shaders] specular map pattern = _orm).

From the _spec map only the roughness can be taken: its alpha is the
Blinn-Phong exponent n / 255, GGX alpha = sqrt(2 / (n + 2)), perceptual
roughness = sqrt(GGX alpha).  Occlusion = 1 and metalness = 0: the OpenMW
format has neither.  Its RGB (strength of the highlight) is not carried
over: in the ORM model every non-metal reflects 4 %.

Textures that already have an _orm map anywhere in the load order are left
alone.  The new maps go into a separate folder (DXT1 with mipmaps); put it
in openmw.cfg like any texture mod.

Usage:
  python spec2orm.py --cfg ".../openmw.cfg" --out ".../mods/ORMfromSpec"
"""
import argparse
import io
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from game import find_in_data, parse_openmw_cfg  # noqa: E402
from vfs import VFS  # noqa: E402

EXTS = (".dds", ".tga", ".png", ".bmp", ".jpg")


def bc1_bytes(img):
    """DXT1 data of one image (no header)."""
    buf = io.BytesIO()
    img.save(buf, format="DDS", pixel_format="DXT1")
    return buf.getvalue()[128:]


def write_dds_bc1_mips(path, img):
    """DXT1 .dds with the full mipmap chain (box filtered)."""
    img = img.convert("RGB")
    w, h = img.size
    levels = []
    cur = img
    while True:
        levels.append(bc1_bytes(cur))
        if cur.size == (1, 1):
            break
        nw, nh = max(cur.size[0] // 2, 1), max(cur.size[1] // 2, 1)
        cur = cur.resize((nw, nh), Image.BOX)
    head = bytearray(128)
    head[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", head, 4, 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000,
                     h, w, len(levels[0]), 0, len(levels))
    struct.pack_into("<II4s", head, 76, 32, 0x4, b"DXT1")
    struct.pack_into("<I", head, 108, 0x1000 | 0x8 | 0x400000)
    with open(path, "wb") as f:
        f.write(bytes(head))
        for lv in levels:
            f.write(lv)


def orm_from_spec(spec):
    a = np.asarray(spec.convert("RGBA"), np.float32)[:, :, 3] / 255.0
    n = a * 255.0
    alpha_ggx = np.sqrt(2.0 / (n + 2.0))
    rough = np.sqrt(alpha_ggx)
    out = np.zeros(a.shape + (3,), np.uint8)
    out[..., 0] = 255
    out[..., 1] = np.clip(rough * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 2] = 0
    return Image.fromarray(out, "RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec", default="_spec", help="suffix of the OpenMW maps")
    ap.add_argument("--orm", default="_orm", help="suffix of the ORM maps")
    args = ap.parse_args()
    cfg = parse_openmw_cfg(args.cfg)
    out_abs = os.path.normcase(os.path.abspath(args.out))
    data_dirs = [d for d in cfg["data"] if os.path.normcase(os.path.abspath(d)) != out_abs]
    bsas = [p for p in (find_in_data(b, data_dirs) for b in cfg["fallback-archive"]) if p]
    vfs = VFS(data_dirs, bsas)
    names = set(vfs.loose)
    for a in vfs.archives:
        names.update(a.files)
    stems = {}
    for nm in names:
        base, ext = os.path.splitext(nm)
        if ext in EXTS:
            stems.setdefault(base, nm)
    spec_suf, orm_suf = args.spec.lower(), args.orm.lower()
    todo = sorted(b for b in stems if b.endswith(spec_suf) and b[: -len(spec_suf)] + orm_suf not in stems)
    print(f"{len(todo)} _spec maps without an ORM map", flush=True)
    done = failed = 0
    for k, base in enumerate(todo):
        try:
            spec = Image.open(io.BytesIO(vfs.read(stems[base])))
            orm = orm_from_spec(spec)
            dst = os.path.join(args.out, *(base[: -len(spec_suf)] + orm_suf + ".dds").split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            write_dds_bc1_mips(dst, orm)
            done += 1
        except Exception as e:  # noqa: BLE001
            print(f"  {stems[base]}: {e}")
            failed += 1
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(todo)}", flush=True)
    print(f"written {done}, failed {failed}")


if __name__ == "__main__":
    main()
