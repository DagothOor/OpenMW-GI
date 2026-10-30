"""Virtual file system that mimics OpenMW's resource lookup.

OpenMW resolves a path like "meshes/x/ex_foo.nif" by checking the data
directories from last to first (later data= lines win), then the BSA
archives.  Paths are case-insensitive and use forward slashes.
"""
import os
import struct


def norm(path):
    """Normalise a game path: lower case, forward slashes, no leading slash."""
    return path.replace("\\", "/").lower().lstrip("/")


class BSA:
    """Reader for Morrowind (TES3) BSA archives."""

    def __init__(self, path):
        self.path = path
        self.files = {}
        with open(path, "rb") as f:
            version, hash_offset, count = struct.unpack("<3I", f.read(12))
            if version != 0x100:
                raise ValueError(f"{path}: not a TES3 BSA")
            sizes = struct.unpack(f"<{2 * count}I", f.read(8 * count))
            name_offsets = struct.unpack(f"<{count}I", f.read(4 * count))
            names_start = f.tell()
            names_blob = f.read(hash_offset - 4 * count - 8 * count)
            data_start = 12 + hash_offset + 8 * count
            for i in range(count):
                start = name_offsets[i]
                end = names_blob.index(b"\0", start)
                name = names_blob[start:end].decode("cp1252", "replace")
                size, offset = sizes[2 * i], sizes[2 * i + 1]
                self.files[norm(name)] = (data_start + offset, size)

    def read(self, name):
        offset, size = self.files[name]
        with open(self.path, "rb") as f:
            f.seek(offset)
            return f.read(size)


class VFS:
    """Layered lookup: loose files in data dirs (last wins), then BSAs."""

    def __init__(self, data_dirs, bsas):
        self.loose = {}
        for d in data_dirs:  # later directories override earlier ones
            if not os.path.isdir(d):
                continue
            for root, _dirs, files in os.walk(d):
                for fn in files:
                    full = os.path.join(root, fn)
                    rel = norm(os.path.relpath(full, d))
                    self.loose[rel] = full
        self.archives = [BSA(b) for b in bsas if os.path.isfile(b)]

    def find(self, name):
        name = norm(name)
        if name in self.loose:
            return ("loose", self.loose[name])
        for bsa in reversed(self.archives):  # later archives win
            if name in bsa.files:
                return ("bsa", bsa)
        return None

    def exists(self, name):
        return self.find(name) is not None

    def read(self, name):
        if name.startswith("albedo:"):
            with open(name[7:], "rb") as f:
                return f.read()
        name = norm(name)
        hit = self.find(name)
        if hit is None:
            raise FileNotFoundError(name)
        kind, src = hit
        if kind == "loose":
            with open(src, "rb") as f:
                return f.read()
        return src.read(name)

    def set_albedo_dirs(self, dirs, suffix=""):
        """Separate albedo textures used for the bake only (e.g. a PBR set
        without baked AO).  Files are matched by name: <stem><suffix>.<ext>
        anywhere under the folders; they win over the game's textures."""
        self.albedo = {}
        suffix = suffix.lower()
        for d in dirs:
            for root, _dirs, files in os.walk(d):
                for fn in files:
                    stem, ext = os.path.splitext(fn.lower())
                    if ext not in (".dds", ".tga", ".png", ".bmp", ".jpg"):
                        continue
                    if suffix:
                        if not stem.endswith(suffix):
                            continue
                        stem = stem[: -len(suffix)]
                    self.albedo[stem] = os.path.join(root, fn)

    def texture(self, name):
        """Resolve a texture the way OpenMW does: try .dds first, then the
        original extension, under textures/."""
        stem = os.path.splitext(os.path.basename(norm(name)))[0]
        if getattr(self, "albedo", None) and stem in self.albedo:
            return "albedo:" + self.albedo[stem]
        name = norm(name)
        if not name.startswith("textures/"):
            name = "textures/" + name
        base, _ext = os.path.splitext(name)
        for cand in (base + ".dds", name):
            if self.exists(cand):
                return cand
        return None
