"""Data for the exterior map in the GUI (gui.py, /mapdata).

- Land cells of the loaded plugins with their world map heights (LAND/WNAM,
  9x9 per cell) and the names of named exterior cells (towns, landmarks).
  Only cell headers and land records are read; the result is cached in
  map_cache.json next to this file, keyed by the plugin files' size and time.
- Baked exterior regions (exteriors.json in the mod folder) with their state:
  current = the shader matches the current templates; outdated = baked, but
  «Обновить шейдеры» has not been run since the templates changed; broken =
  the shader lacks the bake's numbers, the region has to be baked again;
  missing = listed, but its shader file is gone.  Interiors also: olddata =
  the shader is up to date, but the data were baked by an older baker (no
  lamp shares, baked AO or deep shadow maps), to be baked again; grey = the
  grey debug bake.
- The same states for the baked interiors, and where each interior is on
  the map: the exterior cells with a door leading into it (area.py).
"""
import base64
import json
import math
import os
import struct

import area
import rebuild_shaders
import tes3
import writer
from game import find_in_data, parse_openmw_cfg

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "map_cache.json")
CELL = 8192.0
CACHE_VERSION = 2      # raise when the cached content changes


def _scan(path, enc, cells, names):
    """Exterior cells and land records of one plugin into cells/names
    (later plugins override earlier ones)."""
    with open(path, "rb") as f:
        buf = f.read()
    i, n = 0, len(buf)
    while i + 16 <= n:
        tag = buf[i:i + 4]
        size = struct.unpack_from("<I", buf, i + 4)[0]
        data = buf[i + 16:i + 16 + size]
        i += 16 + size
        if tag == b"CELL":
            name, flags, grid = "", 0, None
            dests = set()
            in_refs = False
            for st, sd in tes3._subrecords(data):
                if st in (b"FRMR", b"MVRF"):
                    in_refs = True
                elif not in_refs and st == b"NAME":
                    name = tes3._zstr(sd, enc)
                elif not in_refs and st == b"DATA" and len(sd) >= 12:
                    flags, gx, gy = struct.unpack_from("<Iii", sd, 0)
                    grid = (gx, gy)
                elif in_refs and st == b"DNAM":
                    dests.add(tes3._zstr(sd, enc))   # door to an interior
            if flags & 0x01:
                if name:
                    names.setdefault(name.lower(), [name, set()])[1].update(dests)
                continue
            if grid is None:
                continue
            c = cells.setdefault(grid, {"name": "", "land": False, "wnam": None, "doors": set()})
            c["doors"].update(dests)
            if name:
                c["name"] = name
        elif tag == b"LAND":
            grid, wnam = None, None
            for st, sd in tes3._subrecords(data):
                if st == b"INTV" and len(sd) >= 8:
                    grid = struct.unpack_from("<ii", sd, 0)
                elif st == b"WNAM" and len(sd) >= 81:
                    wnam = sd[:81]
            if grid is None:
                continue
            c = cells.setdefault(tuple(grid), {"name": "", "land": False, "wnam": None, "doors": set()})
            c["land"] = True
            if wnam is not None:
                c["wnam"] = base64.b64encode(wnam).decode("ascii")


def world(cfg_path):
    """Land cells and names of the plugins in openmw.cfg (cached)."""
    cfg = parse_openmw_cfg(cfg_path)
    enc = tes3.ENCODINGS.get(cfg["encoding"], cfg["encoding"])
    files = []
    for c in cfg["content"]:
        if not c.lower().endswith((".esm", ".esp", ".omwaddon")) or c.lower().startswith("interiorgi"):
            continue
        p = find_in_data(c, cfg["data"])
        if p:
            st = os.stat(p)
            files.append([p, st.st_size, int(st.st_mtime)])
    try:
        with open(CACHE, encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("files") == files and cached.get("version") == CACHE_VERSION:
            return cached["world"]
    except (OSError, ValueError, KeyError):
        pass
    cells, interiors = {}, {}
    for p, _s, _t in files:
        _scan(p, enc, cells, interiors)
    links = area.interior_links({g: c["doors"] for g, c in cells.items()},
                                {k: v[1] for k, v in interiors.items()})
    out = {"cells": [[g[0], g[1], c["name"], c["wnam"] or ""] for g, c in sorted(cells.items())
                     if c["land"] or c["name"]],
           # interior: [name, shader, [[x, y], ...]]
           "interiors": [[interiors[k][0], writer.shader_name(interiors[k][0]), sorted(list(g) for g in v)]
                         for k, v in sorted(links.items())]}
    try:
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump({"version": CACHE_VERSION, "files": files, "world": out}, f)
    except OSError:
        pass
    return out


def _state(path, name, exterior):
    if not os.path.exists(path):
        return "missing"
    with open(path, encoding="utf-8", errors="replace") as f:
        s = f.read().replace("\r\n", "\n")
    t, _missing = rebuild_shaders.rebuild_exterior(s, name) if exterior else rebuild_shaders.rebuild_interior(s)
    if t is None or rebuild_shaders.PH.search(t):
        return "broken"
    return "current" if t == s else "outdated"


def baked(out_dir):
    """Baked exterior regions (cell rectangles and state) and interior counts."""
    sh_dir = os.path.join(out_dir, "shaders")
    regions = []
    try:
        with open(os.path.join(out_dir, "exteriors.json"), encoding="utf-8") as f:
            reg = json.load(f)
    except (OSError, ValueError):
        reg = {}
    seen = {}
    for key, e in reg.items():
        shader = e.get("shader", "")
        if shader in seen:
            seen[shader]["names"].append(key)
            continue
        x0, y0, x1, y1 = e["bounds"]
        r = {"names": [key], "shader": shader,
             "cells": [math.floor(x0 / CELL + 1e-3), math.floor(y0 / CELL + 1e-3),
                       math.ceil(x1 / CELL - 1e-3) - 1, math.ceil(y1 / CELL - 1e-3) - 1],
             "state": _state(os.path.join(sh_dir, shader + ".omwfx"), shader, True)}
        seen[shader] = r
        regions.append(r)
    interiors = {"current": 0, "outdated": 0, "broken": 0, "grey": 0, "olddata": 0}
    states = {}     # interior shader name -> state
    if os.path.isdir(sh_dir):
        for fn in sorted(os.listdir(sh_dir)):
            if not fn.startswith("igi_") or not fn.endswith(".omwfx") or fn.startswith("igi_ext_"):
                continue
            name = fn[:-6]
            if name in ("igi_exposure", "igi_flicker") or name.endswith("_backup"):
                continue
            p = os.path.join(sh_dir, fn)
            with open(p, encoding="utf-8", errors="replace") as f:
                head = f.read()
            if "Baked physical interior lighting:" not in head and "LAMP_POS" not in head:
                continue
            st = _state(p, name, False)
            if st == "current" and writer.GREY_MARK in head:
                st = "grey"   # debug bake (all surfaces grey)
            elif st == "current" and not writer.is_current(p):
                st = "olddata"   # shader up to date, the baked data older (no lamp shares, AO, deep shadow maps)
            interiors[st] += 1
            states[name] = st
    return {"regions": regions, "interiors": interiors, "states": states}
