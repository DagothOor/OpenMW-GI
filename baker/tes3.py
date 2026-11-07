"""Minimal reader/writer for Morrowind plugin files (.esm/.esp/.omwaddon).

Reads only what the baker needs and returns the same dict shapes the rest of
the code uses:
  objects  {type, id, mesh}                (Static, Activator, Container, Door, ...)
  Light    {type, id, mesh, data: {radius, color[4], flags "A | B"}, raw}
  Cell     {type, name, data: {flags "IS_INTERIOR | ..."}, atmosphere_data,
            references: [{id, refr_index, file, translation, rotation, scale,
            deleted, destination}], raw_header}
and writes a small plugin (cell headers + light records).

Record layout: 4-byte tag, uint32 size, uint32 unused, uint32 flags, then
sub-records (4-byte tag, uint32 size, data).
"""
import struct

OBJECT_TYPES = {
    b"STAT": "Static", b"ACTI": "Activator", b"CONT": "Container", b"DOOR": "Door",
    b"LIGH": "Light", b"NPC_": "Npc", b"CREA": "Creature", b"LEVC": "LeveledCreature",
    b"MISC": "MiscItem", b"BOOK": "Book", b"ALCH": "Alchemy", b"APPA": "Apparatus",
    b"ARMO": "Armor", b"CLOT": "Clothing", b"WEAP": "Weapon", b"INGR": "Ingredient",
    b"LOCK": "Lockpick", b"PROB": "Probe", b"REPA": "RepairItem", b"LEVI": "LeveledItem",
    b"BODY": "Bodypart",
}
LIGHT_FLAGS = [(0x001, "DYNAMIC"), (0x002, "CAN_CARRY"), (0x004, "NEGATIVE"), (0x008, "FLICKER"),
               (0x010, "FIRE"), (0x020, "OFF_BY_DEFAULT"), (0x040, "FLICKER_SLOW"),
               (0x080, "PULSE"), (0x100, "PULSE_SLOW")]
CELL_FLAGS = [(0x01, "IS_INTERIOR"), (0x02, "HAS_WATER"), (0x04, "ILLEGAL_TO_SLEEP"),
              (0x80, "BEHAVES_LIKE_EXTERIOR")]
RECORD_DELETED = 0x20

ENCODINGS = {"win1250": "cp1250", "win1251": "cp1251", "win1252": "cp1252"}


def _flags_str(value, table):
    return " | ".join(name for bit, name in table if value & bit)


def _zstr(b, enc):
    return b.split(b"\0", 1)[0].decode(enc, errors="replace")


def _subrecords(data):
    i = 0
    n = len(data)
    while i + 8 <= n:
        tag = data[i:i + 4]
        size = struct.unpack_from("<I", data, i + 4)[0]
        yield tag, data[i + 8:i + 8 + size]
        i += 8 + size


def read_plugin(path, encoding="win1252"):
    """Returns (masters [names], records list)."""
    enc = ENCODINGS.get(encoding, encoding)
    with open(path, "rb") as f:
        buf = f.read()
    out = []
    masters = []
    i = 0
    n = len(buf)
    while i + 16 <= n:
        tag = buf[i:i + 4]
        size, _unused, rflags = struct.unpack_from("<III", buf, i + 4)
        data = buf[i + 16:i + 16 + size]
        raw = buf[i:i + 16 + size]
        i += 16 + size
        if tag == b"TES3":
            for st, sd in _subrecords(data):
                if st == b"MAST":
                    masters.append(_zstr(sd, enc))
            continue
        if tag in OBJECT_TYPES:
            r = {"type": OBJECT_TYPES[tag], "deleted": bool(rflags & RECORD_DELETED)}
            for st, sd in _subrecords(data):
                if st == b"NAME":
                    r["id"] = _zstr(sd, enc)
                elif st == b"MODL":
                    r["mesh"] = _zstr(sd, enc)
                elif st == b"DELE":
                    r["deleted"] = True
                elif st == b"LHDT" and tag == b"LIGH" and len(sd) >= 24:
                    _w, _v, _t, radius = struct.unpack_from("<fiii", sd, 0)
                    color = list(sd[16:20])
                    lflags = struct.unpack_from("<I", sd, 20)[0]
                    r["data"] = {"radius": radius, "color": color,
                                 "flags": _flags_str(lflags, LIGHT_FLAGS), "flag_bits": lflags}
            if "id" not in r:
                continue
            if tag == b"LIGH":
                r["raw"] = raw
            out.append(r)
        elif tag == b"CELL":
            out.append(_read_cell(data, raw, rflags, enc))
        elif tag == b"LAND":
            land = _read_land(data)
            if land is not None:
                out.append(land)
        elif tag == b"LTEX":
            lt = {"type": "LandTexture", "id": "", "index": -1, "texture": ""}
            for st, sd in _subrecords(data):
                if st == b"NAME":
                    lt["id"] = _zstr(sd, enc)
                elif st == b"INTV" and len(sd) >= 4:
                    lt["index"] = struct.unpack_from("<i", sd, 0)[0]
                elif st == b"DATA":
                    lt["texture"] = _zstr(sd, enc)
            out.append(lt)
    return masters, out


def _read_cell(data, raw, rflags, enc):
    c = {"type": "Cell", "name": "", "data": {"flags": ""}, "references": [],
         "deleted": bool(rflags & RECORD_DELETED)}
    header = []      # sub-records of the cell header (before the first reference)
    ref = None
    in_refs = False
    for st, sd in _subrecords(data):
        if st == b"FRMR":
            in_refs = True
            if ref is not None:
                c["references"].append(ref)
            num = struct.unpack_from("<I", sd, 0)[0]
            ref = {"refr_index": num & 0xFFFFFF, "mast_index": num >> 24,
                   "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": 1.0}
            continue
        if st == b"MVRF":
            in_refs = True
            if ref is not None:
                c["references"].append(ref)
            ref = None
            continue
        if not in_refs:
            header.append((st, sd))
            if st == b"NAME":
                c["name"] = _zstr(sd, enc)
            elif st == b"DATA" and len(sd) >= 12:
                fl, gx, gy = struct.unpack_from("<Iii", sd, 0)
                c["data"] = {"flags": _flags_str(fl, CELL_FLAGS)}
                c["grid"] = (gx, gy)
            elif st == b"AMBI" and len(sd) >= 16:
                c["atmosphere_data"] = {"ambient_color": list(sd[0:4]), "sunlight_color": list(sd[4:8]),
                                        "fog_color": list(sd[8:12]),
                                        "fog_density": struct.unpack_from("<f", sd, 12)[0] if len(sd) >= 16 else 0.0}
            continue
        if ref is None:
            continue
        if st == b"NAME":
            ref["id"] = _zstr(sd, enc)
        elif st == b"XSCL":
            ref["scale"] = struct.unpack_from("<f", sd, 0)[0]
        elif st == b"DATA" and len(sd) >= 24:
            v = struct.unpack_from("<6f", sd, 0)
            ref["translation"] = list(v[:3])
            ref["rotation"] = list(v[3:])
        elif st == b"DELE":
            ref["deleted"] = True
        elif st == b"DNAM":
            ref["destination"] = {"cell": _zstr(sd, enc)}
        elif st == b"DODT":
            ref.setdefault("destination", {"cell": ""})
    if ref is not None:
        c["references"].append(ref)
    c["references"] = [r for r in c["references"] if "id" in r]
    c["raw_header"] = header
    return c


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------
def _sub(tag, data):
    return tag + struct.pack("<I", len(data)) + data


def _rec(tag, body, flags=0):
    return tag + struct.pack("<III", len(body), 0, flags) + body


def _z(s, enc, size=None):
    b = s.encode(enc, errors="replace")
    if size is None:
        return b + b"\0"
    return b[:size - 1].ljust(size, b"\0")


# Ambient of the baked interiors in the engine's frame.  The cell shader
# replaces the engine's light by the baked one (frame x E / L_eng, at most 16
# times brighter: the frame is 8 bit).  With the designer's dim ambient the
# frame held next to nothing beyond the engine lamps' radius (the engine's
# light ends at 2 x radius), so the baked light could not show there: a
# bright disc under every torch, black corners.  A fixed grey ambient gives
# every surface a carrier (its albedo x 0.25 linear) that the shader divides
# out again (it is in L_eng): it is never seen.  sRGB 137 = 0.25 linear.
CARRIER_AMBIENT = 137
# Off since 07.11: the carrier gave no measured improvement (the sharp
# lamp edges in Moonmoth came from the hard shadow test beyond 2 x radius)
# and it scales any mismatch between L_eng and the core shaders' ambient
# term.  With False the designer's ambient stays in the ESP; a rebuild
# puts it back where the carrier was set (writer.update_ambient).
USE_CARRIER = False


def restore_ambient(path, colours, encoding="win1252"):
    """Undoes patch_ambient: cells whose ambient is the carrier get their
    designer colour back from colours {lower name: (r, g, b) 0..255}.
    Returns the number of cells changed."""
    enc = ENCODINGS.get(encoding, encoding)
    with open(path, "rb") as f:
        buf = bytearray(f.read())
    c = CARRIER_AMBIENT
    done = 0
    i = 0
    n = len(buf)
    while i + 16 <= n:
        tag = bytes(buf[i:i + 4])
        size = struct.unpack_from("<I", buf, i + 4)[0]
        if tag == b"CELL":
            j = i + 16
            end = j + size
            name = None
            ambi = None
            while j + 8 <= end:
                st = bytes(buf[j:j + 4])
                ss = struct.unpack_from("<I", buf, j + 4)[0]
                if st == b"NAME":
                    name = _zstr(bytes(buf[j + 8:j + 8 + ss]), enc)
                elif st == b"AMBI" and ss >= 16:
                    ambi = j + 8
                j += 8 + ss
            if (name is not None and ambi is not None and tuple(buf[ambi:ambi + 3]) == (c, c, c)
                    and name.lower() in colours):
                buf[ambi:ambi + 3] = bytes(colours[name.lower()])
                done += 1
        i += 16 + size
    if done:
        with open(path, "wb") as f:
            f.write(bytes(buf))
    return done


def patch_ambient(path, encoding="win1252"):
    """Sets the ambient of every CELL in an existing plugin (InteriorGI.esp)
    to the grey carrier, in place (same sizes).  Returns {cell name (lower
    case): (r, g, b)} of the cells whose ambient was not the carrier yet:
    the designer's colour, copied there from the masters at bake time."""
    enc = ENCODINGS.get(encoding, encoding)
    with open(path, "rb") as f:
        buf = bytearray(f.read())
    found = {}
    i = 0
    n = len(buf)
    c = CARRIER_AMBIENT
    while i + 16 <= n:
        tag = bytes(buf[i:i + 4])
        size = struct.unpack_from("<I", buf, i + 4)[0]
        if tag == b"CELL":
            j = i + 16
            end = j + size
            name = None
            ambi = None
            while j + 8 <= end:
                st = bytes(buf[j:j + 4])
                ss = struct.unpack_from("<I", buf, j + 4)[0]
                if st == b"NAME":
                    name = _zstr(bytes(buf[j + 8:j + 8 + ss]), enc)
                elif st == b"AMBI" and ss >= 16:
                    ambi = j + 8
                j += 8 + ss
            if name is not None and ambi is not None and tuple(buf[ambi:ambi + 3]) != (c, c, c):
                found[name.lower()] = tuple(buf[ambi:ambi + 3])
                buf[ambi:ambi + 3] = bytes([c, c, c])
        i += 16 + size
    if found:
        with open(path, "wb") as f:
            f.write(bytes(buf))
    return found


def write_plugin(path, masters, cells, lights, author, description, encoding="win1252"):
    """masters: [(name, size)]; cells: cell dicts (header replaced, sunlight 0);
    lights: light dicts with 'raw' and new 'flag_bits'."""
    enc = ENCODINGS.get(encoding, encoding)
    body_recs = []
    for c in cells:
        subs = []
        for st, sd in c["raw_header"]:
            if st == b"AMBI" and len(sd) >= 16:
                # sunlight 0; ambient = the grey carrier if USE_CARRIER
                if USE_CARRIER:
                    c = CARRIER_AMBIENT
                    sd = bytes([c, c, c]) + sd[3:]
                sd = sd[0:4] + bytes([0, 0, 0, sd[7]]) + sd[8:]
            subs.append(_sub(st, sd))
        body_recs.append(_rec(b"CELL", b"".join(subs)))
    for r in lights:
        raw = r["raw"]
        size, _u, rflags = struct.unpack_from("<III", raw, 4)
        subs = []
        for st, sd in _subrecords(raw[16:16 + size]):
            if st == b"LHDT" and len(sd) >= 24:
                sd = sd[:20] + struct.pack("<I", r["data"]["flag_bits"]) + sd[24:]
                if r["data"].get("radius_new") is not None:
                    c = r["data"]["color_new"]
                    sd = sd[:12] + struct.pack("<i", int(r["data"]["radius_new"])) + \
                        bytes([c[0], c[1], c[2], sd[19]]) + sd[20:]
            subs.append(_sub(st, sd))
        body_recs.append(_rec(b"LIGH", b"".join(subs), rflags))
    hedr = struct.pack("<fI", 1.3, 0) + _z(author, enc, 32) + _z(description, enc, 256) + \
        struct.pack("<I", len(body_recs))
    head = [_sub(b"HEDR", hedr)]
    for name, size in masters:
        head.append(_sub(b"MAST", _z(name, enc)))
        head.append(_sub(b"DATA", struct.pack("<Q", size)))
    with open(path, "wb") as f:
        f.write(_rec(b"TES3", b"".join(head)))
        for r in body_recs:
            f.write(r)


def _read_land(data):
    """LAND: heights (65x65, game units) and texture indices (16x16, plugin-local
    LTEX index + 1, 0 = default texture)."""
    import numpy as np
    land = {"type": "Land", "grid": None, "heights": None, "vtex": None}
    for st, sd in _subrecords(data):
        if st == b"INTV" and len(sd) >= 8:
            land["grid"] = struct.unpack_from("<ii", sd, 0)
        elif st == b"VHGT" and len(sd) >= 4 + 65 * 65:
            off = struct.unpack_from("<f", sd, 0)[0]
            d = np.frombuffer(sd, np.int8, 65 * 65, 4).astype(np.float64).reshape(65, 65)
            h = np.zeros((65, 65))
            base = off
            for y in range(65):
                base += d[y, 0]
                h[y] = base + np.concatenate([[0.0], np.cumsum(d[y, 1:])])
            land["heights"] = h * 8.0          # [y, x], 128 units apart
        elif st == b"VTEX" and len(sd) >= 512:
            raw = np.frombuffer(sd, np.uint16, 256)
            t = np.zeros((16, 16), np.int32)
            i = 0
            for y1 in range(4):
                for x1 in range(4):
                    for y2 in range(4):
                        for x2 in range(4):
                            t[y1 * 4 + y2, x1 * 4 + x2] = raw[i]
                            i += 1
            land["vtex"] = t                   # [y, x]
    if land["grid"] is None:
        return None
    return land
