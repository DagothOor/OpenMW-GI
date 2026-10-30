"""Removes the darkening painted into the vertex colours of vanilla models,
keeps vertex colours made by the user (AO baked in Blender etc.).

Vanilla Morrowind models carry hand painted shading in their vertex colours:
a fake of light and shadow from the time the game had no lighting of its
own.  With baked GI that darkening is counted twice.  This tool writes
copies of such models into a separate folder, with the shading taken out of
the vertex colours: the gradients of light and shadow are removed, the
overall tone of each part, the colour tint and the vertex alpha stay.

Which models are processed: those the game takes from the vanilla archives
(Morrowind/Tribunal/Bloodmoon .bsa) and from the folders given with
--vanilla-dir (mods that only repack vanilla models, e.g. the Morrowind
Optimization Patch).  Everything else (replacers, your own models with AO)
is left alone: the copies only replace a model where the game would load a
vanilla one.

Usage:
  python vcfix.py --cfg ".../openmw.cfg" --out ".../mods/VertexColorFix"
                  [--vanilla-dir ".../mods/optimization patch"]
The output folder must be added to openmw.cfg right after the vanilla data
and the folders given with --vanilla-dir, before the other mods.
"""
import argparse
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "es3lib"))

from es3 import nif  # noqa: E402
from game import find_in_data, parse_openmw_cfg  # noqa: E402
from vfs import VFS, norm  # noqa: E402

LUM = np.array([0.2126, 0.7152, 0.0722])


def neutral(vc):
    """Vanilla vertex colours without the painted shading.  The painting mixes
    two things: gradients from vertex to vertex (a fake of light and shadow:
    dark corners, dark undersides) and an overall tone of a whole part
    (a darker trim, a dirty wall section: the colour of the material).  The
    gradients are removed, the part's tone is kept: every vertex gets the
    median brightness of its shape, with its own hue.  Near black colours
    carry no reliable hue and become grey of that brightness."""
    rgb = vc[:, :3]
    mx = rgb.max(1, keepdims=True)
    level = float(np.median(mx)) if len(mx) else 1.0
    hue = np.where(mx > 0.05, rgb / np.maximum(mx, 1e-6), 1.0)
    res = vc.copy()
    res[:, :3] = np.clip(hue * level, 0.0, 1.0)
    return res


def uses_vc_for_light(obj):
    """True if the engine uses this shape's vertex colours as diffuse and
    ambient colour (not as glow, not ignored)."""
    for p in obj.properties:
        if isinstance(p, nif.NiVertexColorProperty):
            return p.source_vertex_mode == 2  # 0 ignored, 1 glow, 2 diffuse+ambient
    return True


def process(data, min_dark):
    """Return the fixed NIF bytes, or None if the model has nothing to fix."""
    fd, tmp = tempfile.mkstemp(suffix=".nif")
    os.write(fd, data)
    os.close(fd)
    try:
        stream = nif.NiStream()
        stream.load(tmp)
        changed = False
        for obj in stream.objects():
            if not isinstance(obj, (nif.NiTriShape, nif.NiTriStrips)) or obj.data is None:
                continue
            d = obj.data
            if d.vertex_colors is None or len(d.vertex_colors) == 0 or not uses_vc_for_light(obj):
                continue
            vc = np.asarray(d.vertex_colors, np.float64)
            mxv = vc[:, :3].max(1)
            if mxv.max() - mxv.min() < min_dark:
                continue  # no shading worth removing
            d.vertex_colors = neutral(vc).astype(np.float32)
            changed = True
        if not changed:
            return None
        stream.save(tmp)
        with open(tmp, "rb") as f:
            return f.read()
    finally:
        os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vanilla-dir", action="append", default=[],
                    help="data folder whose models are vanilla repacks (processed too)")
    ap.add_argument("--min-dark", type=float, default=0.05,
                    help="skip models whose darkest vertex is brighter than 1 - this")
    args = ap.parse_args()

    cfg = parse_openmw_cfg(args.cfg)
    data_dirs = [d for d in cfg["data"] if os.path.normcase(os.path.abspath(d)) != os.path.normcase(os.path.abspath(args.out))]
    bsas = [p for p in (find_in_data(b, data_dirs) for b in cfg["fallback-archive"]) if p]
    vfs = VFS(data_dirs, bsas)
    vanilla_dirs = [os.path.normcase(os.path.abspath(d)) for d in args.vanilla_dir]

    names = set()
    for a in vfs.archives:
        names.update(n for n in a.files if n.endswith(".nif"))
    names.update(n for n in vfs.loose if n.endswith(".nif"))

    done = skipped_user = unchanged = failed = 0
    for name in sorted(names):
        kind, src = vfs.find(name)
        if kind == "loose":
            full = os.path.normcase(os.path.abspath(src))
            if not any(full.startswith(v + os.sep) for v in vanilla_dirs):
                skipped_user += 1
                continue
        try:
            fixed = process(vfs.read(name), args.min_dark)
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: {e}")
            failed += 1
            continue
        if fixed is None:
            unchanged += 1
            continue
        dst = os.path.join(args.out, *name.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(fixed)
        done += 1
        if done % 200 == 0:
            print(f"  {done} models written", flush=True)
    print(f"written {done}, without darkening {unchanged}, left alone (replacers) {skipped_user}, failed {failed}")


if __name__ == "__main__":
    main()
