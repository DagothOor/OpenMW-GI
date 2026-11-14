"""Read the OpenMW setup: data directories, content files, BSAs, cells.

Plugins are read by tes3.py (no external tools).
"""
import json
import os
import re
import subprocess

from vfs import VFS


def parse_openmw_cfg(path):
    """Return dict with lists: data, content, fallback-archive, fallback."""
    out = {"data": [], "content": [], "fallback-archive": [], "fallback": {}, "encoding": "win1252"}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if val.startswith('"') and val.endswith('"'):
                val = val[1:-1].replace('&"', '"').replace("&&", "&")
            if key == "encoding":
                out["encoding"] = val
            elif key == "fallback":
                k, _, v = val.partition(",")
                out["fallback"][k] = v
            elif key in out:
                out[key].append(val)
    return out


def esm_to_json(esm_path, cache_dir, tes3conv="tes3conv"):
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.basename(esm_path)
    dst = os.path.join(cache_dir, base + ".json")
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(esm_path):
        subprocess.run([tes3conv, esm_path, dst], check=True)
    with open(dst, encoding="utf-8") as f:
        return json.load(f)


def find_in_data(name, data_dirs):
    """Content files are looked up in data dirs, last directory wins."""
    for d in reversed(data_dirs):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
        # case-insensitive fallback
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.lower() == name.lower():
                    return os.path.join(d, fn)
    return None


class Game:
    def __init__(self, data_dirs, content, archives, cache_dir=None, tes3conv=None, encoding="win1252"):
        import tes3
        self.data_dirs = data_dirs
        bsas = [find_in_data(a, data_dirs) for a in archives]
        self.vfs = VFS(data_dirs, [b for b in bsas if b])
        self.records = {}
        self.cells = {}
        self.exteriors = {}      # (x, y) -> merged exterior cell
        self.lands = {}          # (x, y) -> land dict with "ltex" (file's LTEX table)
        order = [c.lower() for c in content]
        for fi, name in enumerate(content):
            path = find_in_data(name, data_dirs)
            if path is None:
                print(f"content file not found: {name}")
                continue
            print(f"reading {name}", flush=True)
            masters, recs = tes3.read_plugin(path, encoding)
            # reference numbers: high byte 0 = this file, n = n-th master
            files = [fi] + [order.index(m.lower()) if m.lower() in order else -1 for m in masters]
            ltex = {}
            for r in recs:
                if r["type"] == "LandTexture":
                    ltex[r["index"]] = r["texture"]
            for r in recs:
                if r["type"] == "LandTexture":
                    continue
                if r["type"] == "Land":
                    r["ltex"] = ltex
                    if r["heights"] is None and r["grid"] in self.lands:
                        r["heights"] = self.lands[r["grid"]]["heights"]
                    if r["vtex"] is None and r["grid"] in self.lands:
                        r["vtex"] = self.lands[r["grid"]]["vtex"]
                        r["ltex"] = self.lands[r["grid"]]["ltex"]
                    self.lands[r["grid"]] = r
                    continue
                r["src"] = fi   # content index of the file this record comes from
                if r["type"] == "Cell":
                    for x in r["references"]:
                        mi = x.get("mast_index", 0)
                        x["file"] = files[mi] if mi < len(files) else -1
                    self._merge_cell(r)
                elif r.get("deleted"):
                    self.records.pop(r["id"].lower(), None)
                else:
                    self.records[r["id"].lower()] = r

    def _merge_cell(self, r):
        flags = r.get("data", {}).get("flags", "")
        if "IS_INTERIOR" not in flags:
            store, key = self.exteriors, tuple(r.get("grid", (0, 0)))
        else:
            store, key = self.cells, r["name"].lower()
        old = store.get(key)
        # every file that has this cell (masters of a plugin overriding it)
        r["src_files"] = sorted(set((old or {}).get("src_files", [])) | {r.get("src", -1)})
        if old is None:
            store[key] = r
            return
        # later plugin: header replaces, references merge by (file, index)
        refs = {(x.get("file", 0), x["refr_index"]): x for x in old.get("references", [])}
        for x in r.get("references", []):
            refs[(x.get("file", 0), x["refr_index"])] = x
        merged = dict(r)
        merged["references"] = list(refs.values())
        if "atmosphere_data" not in merged and "atmosphere_data" in old:
            merged["atmosphere_data"] = old["atmosphere_data"]
        store[key] = merged

    def interior_cells(self):
        """True interiors only: cells flagged as 'behave like exterior' get sun
        and sky in OpenMW and are skipped."""
        out = []
        for c in self.cells.values():
            flags = c.get("data", {}).get("flags", "")
            if "BEHAVES_LIKE_EXTERIOR" in flags:
                continue
            out.append(c)
        return sorted(out, key=lambda c: c["name"].lower())
