"""Writes the sharpness of the highlight into the alpha of OpenMW _spec maps,
taken from glTF ORM maps (G = perceptual roughness) of the same textures.

OpenMW reads a _spec map as RGB = strength and colour of the highlight,
alpha = Blinn-Phong exponent n / 255.  Most _spec maps have no alpha, which
reads as n = 255, the sharpest possible highlight.  Here:
    GGX alpha = roughness^2
    n = 2 / GGX alpha^2 - 2      (the usual Blinn-Phong <-> GGX conversion,
                                  the inverse of the one in lighting_pbr.glsl)
    map alpha = n / 255
Metalness does not change the sharpness and is not used.  RGB of the _spec
map is kept as it is.  The ORM map is resized to the _spec map.

The new maps (DXT5 with mipmaps, same names) go into a separate folder;
put it in openmw.cfg after the folder with the original _spec maps.

Usage:
  python spec_alpha.py --spec-dir ".../Spec Maps/textures" --orm-dir ".../done textures/orm"
                       --out ".../mods/Spec Maps Alpha"
"""
import argparse
import io
import os
import struct
import sys

import numpy as np
from PIL import Image


def dxt5_bytes(img):
    """DXT5 data of one image (no header)."""
    buf = io.BytesIO()
    img.save(buf, format="DDS", pixel_format="DXT5")
    return buf.getvalue()[128:]


def write_dds_dxt5_mips(path, img):
    """DXT5 .dds with the full mipmap chain (box filtered)."""
    img = img.convert("RGBA")
    w, h = img.size
    levels = []
    cur = img
    while True:
        levels.append(dxt5_bytes(cur))
        if cur.size == (1, 1):
            break
        cur = cur.resize((max(cur.size[0] // 2, 1), max(cur.size[1] // 2, 1)), Image.BOX)
    head = bytearray(128)
    head[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", head, 4, 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000,
                     h, w, len(levels[0]), 0, len(levels))
    struct.pack_into("<II4s", head, 76, 32, 0x4, b"DXT5")
    struct.pack_into("<I", head, 108, 0x1000 | 0x8 | 0x400000)
    with open(path, "wb") as f:
        f.write(bytes(head))
        for lv in levels:
            f.write(lv)


def alpha_from_roughness(r):
    """Map alpha (0..1) from perceptual roughness (0..1)."""
    a2 = np.maximum(np.clip(r, 0.0, 1.0) ** 4, 1e-6)   # GGX alpha squared
    n = 2.0 / a2 - 2.0
    return np.clip(n / 255.0, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-dir", required=True, help="folder with the _spec maps")
    ap.add_argument("--orm-dir", required=True, help="folder with the _orm maps")
    ap.add_argument("--out", required=True, help="new mod folder (textures/ is created in it)")
    args = ap.parse_args()
    specs = {f.lower(): f for f in os.listdir(args.spec_dir)}
    out_dir = os.path.join(args.out, "textures")
    os.makedirs(out_dir, exist_ok=True)
    done = missing = 0
    for f in sorted(os.listdir(args.orm_dir)):
        base, ext = os.path.splitext(f)
        if not base.lower().endswith("_orm") or ext.lower() != ".dds":
            continue
        name = base[:-4] + "_spec.dds"
        src = specs.get(name.lower())
        if src is None:
            print(f"no _spec map for {f}")
            missing += 1
            continue
        spec = np.asarray(Image.open(os.path.join(args.spec_dir, src)).convert("RGBA"), np.float32) / 255.0
        h, w = spec.shape[:2]
        orm = Image.open(os.path.join(args.orm_dir, f)).convert("RGB")
        g = orm.getchannel("G")
        if g.size != (w, h):
            g = g.resize((w, h), Image.BILINEAR)
        r = np.asarray(g, np.float32) / 255.0
        spec[..., 3] = alpha_from_roughness(r)
        img = Image.fromarray(np.clip(spec * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA")
        write_dds_dxt5_mips(os.path.join(out_dir, src), img)
        a = spec[..., 3] * 255.0
        print(f"{src}: roughness {r.mean():.2f}, exponent median {np.median(a):.1f}")
        done += 1
    print(f"done {done}, without a _spec map {missing} -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
