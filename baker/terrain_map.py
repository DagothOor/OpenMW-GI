"""Terrain horizon map for distant sun shadows, made from Liam's baked
horizon map (LiamsScreenspaceLightingShaders, textures/horizon_ao_map.png:
Vvardenfell and the Tamriel Rebuilt mainland, terrain only, one texel per
128 units = per terrain vertex).

What the PNG holds (measured against the vanilla terrain heights, 20000
points of Vvardenfell, see the session notes):
  R: horizon angle towards the east, G: towards the west, both traced about
     10 degrees south of the east-west line (the sun's arc in OpenMW runs
     south of the zenith: weather.cpp, sun (400 o, -75, ...));
     value v -> slope = K * tan(v * pi / 2) with K = 0.244: the bake
     exaggerated every slope about four times (Liam's shader multiplies by
     0.225 "Angle Scale"); the residual error is about 2 degrees RMS;
  B: Liam's ambient occlusion, not used here;
  rows: north at the top; pixel (col, row) belongs to the terrain vertex
     (col + 1, 5888 - row) counted from world (-229376, -475136) in steps
     of 128 units (Liam's shader samples it half a texel off).

Output: textures/interiorgi/igi_terrain_hor.dds, 8-bit luminance-alpha
(L = east, A = west, Liam's encoding kept: finer near the horizon than a
re-encoding would be), texel i at the vertex i (row 0 = south), with
mipmaps (averaged) for distant terrain.

python terrain_map.py --png <horizon_ao_map.png> --out <mod folder>
"""
import argparse
import os
import struct

import numpy as np

ORIGIN = (-229376.0, -475136.0)   # world position of vertex (0, 0)
STEP = 128.0
K = 0.244


def realign(png_rgb):
    """(5888, 4992, 3) PNG -> (H, W, 2) east/west at the vertices, row 0 = south."""
    H, W = png_rgb.shape[:2]
    iy = np.arange(H)
    ix = np.arange(W)
    rows = np.clip(H - iy, 0, H - 1)
    cols = np.clip(ix - 1, 0, W - 1)
    return png_rgb[rows][:, cols, :2]


def mip_chain(img):
    """img (H, W, 2) uint8 -> list of levels, each half the size (floor), averaged."""
    levels = [img]
    cur = img.astype(np.float32)
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        h, w = cur.shape[:2]
        h2, w2 = max(h // 2, 1), max(w // 2, 1)
        c = cur[:h2 * 2 if h > 1 else 1, :w2 * 2 if w > 1 else 1]
        if h > 1:
            c = 0.5 * (c[0::2] + c[1::2])
        if w > 1:
            c = 0.5 * (c[:, 0::2] + c[:, 1::2])
        cur = c
        levels.append(np.clip(np.round(cur), 0, 255).astype(np.uint8))
    return levels


def write_dds_la8(path, levels):
    H, W = levels[0].shape[:2]
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x20000   # caps|height|width|pixfmt|pitch|mipmapcount
    header = struct.pack("<4sIIIIIII11I", b"DDS ", 124, DDSD, H, W, W * 2, 0, len(levels), *([0] * 11))
    # DDPF_LUMINANCE | DDPF_ALPHAPIXELS, 16 bits: L in the low byte, A in the high byte
    pixfmt = struct.pack("<IIIIIIII", 32, 0x20000 | 0x1, 0, 16, 0x00FF, 0, 0, 0xFF00)
    caps = struct.pack("<IIIII", 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)   # texture|complex|mipmap
    with open(path, "wb") as f:
        f.write(header + pixfmt + caps)
        for lv in levels:
            f.write(np.ascontiguousarray(lv).tobytes())


def build(png_path, out_dir):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    rgb = np.asarray(Image.open(png_path).convert("RGB"))
    img = realign(rgb)
    tex_dir = os.path.join(out_dir, "textures", "interiorgi")
    os.makedirs(tex_dir, exist_ok=True)
    out = os.path.join(tex_dir, "igi_terrain_hor.dds")
    write_dds_la8(out, mip_chain(img))
    print(f"terrain horizon map: {img.shape[1]} x {img.shape[0]} -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", required=True)
    ap.add_argument("--out", required=True, help="mod folder")
    a = ap.parse_args()
    build(a.png, a.out)
