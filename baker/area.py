"""Where interiors are on the exterior map: through their doors.

An interior belongs to the exterior cell that has a door leading into it,
and every interior reached from there through interior doors (the levels
of a Vivec canton, a manor's basement) belongs to the same cell.  An
interior can belong to several cells (two entrances).

Used by bake_interiors.py (--box: bake the interiors of a map area) and by
map_data.py (interiors shown per cell on the GUI map).
"""


def interior_links(ext_doors, int_doors):
    """ext_doors: {(x, y): set of destination cell names} of the exterior
    cells; int_doors: {interior name lower case: set of destination names}.
    Returns {interior name lower case: set of (x, y)}."""
    links = {}
    for grid, dests in ext_doors.items():
        stack = [d.lower() for d in dests if d]
        seen = set()
        while stack:
            name = stack.pop()
            if name in seen or name not in int_doors:
                continue
            seen.add(name)
            links.setdefault(name, set()).add(tuple(grid))
            stack.extend(d.lower() for d in int_doors[name] if d)
    return links


def doors_of_game(game):
    """(ext_doors, int_doors) from a game.Game (merged plugins)."""
    ext_doors, int_doors = {}, {}
    for grid, c in game.exteriors.items():
        ext_doors[tuple(grid)] = {r["destination"]["cell"] for r in c.get("references", [])
                                  if not r.get("deleted") and r.get("destination", {}).get("cell")}
    for c in game.cells.values():
        int_doors[c["name"].lower()] = {r["destination"]["cell"] for r in c.get("references", [])
                                        if not r.get("deleted") and r.get("destination", {}).get("cell")}
    return ext_doors, int_doors


def in_boxes(grids, boxes):
    """True if any of the cells lies in one of the boxes (x0, y0, x1, y1)."""
    for x, y in grids:
        for x0, y0, x1, y1 in boxes:
            if min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1):
                return True
    return False
