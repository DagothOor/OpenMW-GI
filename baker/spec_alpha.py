"""Writes the sharpness of the highlight into the alpha of OpenMW _spec maps,
taken from glTF ORM maps (G = perceptual roughness) of the same textures.

OpenMW reads a _spec map as RGB = strength and colour of the highlight,
alpha = Blinn-Phong exponent n / 255.  Most _spec maps have no alpha, which
reads as n = 255, the sharpest possible highlight.  Here:
    GGX alpha = roughness^2
    n = 2 / GGX alpha^2 - 2      (the usual Blinn-Phong <-> GGX conversion,
                                  the inverse of the one in lighting_pbr.glsl)
    map alpha = n / 255
Metalness does not change the sharpness.  RGB: the strength the mod drew
was meant for its sharp highlight (n = 255); with the real, broad one it
would shine 2-3 times too much and in the map's tint.  So RGB is taken from
the ORM map too: reflectance F0 = 0.04 for non-metal, the albedo (diffuse
texture, linear) for metal, mixed by metalness, written as ks = F0 (n + 2) / 8
(what lighting_pbr.glsl turns back into F0).  Without --diffuse-dir RGB stays
as it is.  ORM and diffuse are resized to the _spec map.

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


Q = np.array([31.0, 63.0, 31.0])   # 5-6-5 bits per channel


def bc1_color_blocks(rgb):
    """Colour halves (8 bytes each) of DXT blocks, row-major blocks.

    Pillow's encoder loses small values (an F0 of 0.02 is under one 5-bit
    step and became 0 or 0.032 per channel: a green highlight).  Here the
    endpoints are the block's bounding box rounded outwards to 5-6-5, so the
    1/3 and 2/3 points of the palette fall between the steps."""
    h, w = rgb.shape[:2]
    b = rgb.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    hi = np.ceil(b.max(1) * Q - 1e-6)
    lo = np.floor(b.min(1) * Q + 1e-6)
    hi = np.clip(hi, 0, Q)
    lo = np.clip(lo, 0, Q)
    same = np.all(hi == lo, axis=1)
    up = same & (hi[:, 2] < Q[2])
    hi[up, 2] += 1
    down = same & ~up
    lo[down, 2] -= 1
    c0 = (hi[:, 0].astype(np.uint32) << 11) | (hi[:, 1].astype(np.uint32) << 5) | hi[:, 2].astype(np.uint32)
    c1 = (lo[:, 0].astype(np.uint32) << 11) | (lo[:, 1].astype(np.uint32) << 5) | lo[:, 2].astype(np.uint32)
    p0, p1 = hi / Q, lo / Q
    pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], 1)          # (N, 4, 3)
    d = ((b[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)                  # (N, 16, 4)
    idx = d.argmin(-1).astype(np.uint32)
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    out = np.zeros((b.shape[0], 8), np.uint8)
    out[:, 0] = c0 & 255
    out[:, 1] = c0 >> 8
    out[:, 2] = c1 & 255
    out[:, 3] = c1 >> 8
    for k in range(4):
        out[:, 4 + k] = (bits >> (8 * k)) & 255
    return out


def dxt5_bytes(img):
    """DXT5 data of one image (no header): Pillow's alpha blocks, own colour blocks."""
    buf = io.BytesIO()
    img.save(buf, format="DDS", pixel_format="DXT5")
    data = bytearray(buf.getvalue()[128:])
    w, h = img.size
    if w % 4 == 0 and h % 4 == 0:
        rgb = np.asarray(img.convert("RGB"), np.float32) / 255.0
        col = bc1_color_blocks(rgb)
        blocks = np.frombuffer(bytes(data), np.uint8).reshape(-1, 16).copy()
        blocks[:, 8:] = col
        data = bytearray(blocks.tobytes())
    return bytes(data)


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
    ap.add_argument("--diffuse-dir", default="", help="folder with the diffuse textures (same names): RGB from ORM")
    args = ap.parse_args()
    specs = {f.lower(): f for f in os.listdir(args.spec_dir)}
    diffuse = {f.lower(): f for f in os.listdir(args.diffuse_dir)} if args.diffuse_dir else {}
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
        if orm.size != (w, h):
            orm = orm.resize((w, h), Image.BILINEAR)
        ormv = np.asarray(orm, np.float32) / 255.0
        r = ormv[..., 1]
        spec[..., 3] = alpha_from_roughness(r)
        if args.diffuse_dir:
            dname = diffuse.get((base[:-4] + ".dds").lower())
            if dname is None:
                print(f"no diffuse texture for {f}, RGB kept")
            else:
                dif = Image.open(os.path.join(args.diffuse_dir, dname)).convert("RGB")
                if dif.size != (w, h):
                    dif = dif.resize((w, h), Image.BILINEAR)
                alb = (np.asarray(dif, np.float32) / 255.0) ** 2.2
                metal = ormv[..., 2:3]
                f0 = 0.04 * (1.0 - metal) + alb * metal
                n = spec[..., 3:4] * 255.0
                spec[..., :3] = np.clip(f0 * (n + 2.0) / 8.0, 0.0, 1.0)
        img = Image.fromarray(np.clip(spec * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA")
        write_dds_dxt5_mips(os.path.join(out_dir, src), img)
        a = spec[..., 3] * 255.0
        print(f"{src}: roughness {r.mean():.2f}, exponent median {np.median(a):.1f}")
        done += 1
    print(f"done {done}, without a _spec map {missing} -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
