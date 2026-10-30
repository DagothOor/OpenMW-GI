import re
def min_combine(s):
    """one light, one shadow mask: the occluders the shadow map knows and
    those the screen space shadow sees are joined (min), not multiplied"""
    s = s.replace("Sphys *= contactShadow(P, N, l, 1e9, rnd);",
                  "Sphys = min(Sphys, contactShadow(P, N, l, 1e9, rnd));   // one mask: min, not product")
    s = re.sub(r"dl \*= contactShadow\(([^;]*)\);(  // stop before the lamp's own mesh)?\n(\s*)dl \*= lampVisibility\(([^;]*)\);",
               r"dl *= min(contactShadow(\1), lampVisibility(\4));   // one mask: min, not product", s)
    s = re.sub(r"Sphys = Sh \* S;[^\n]*", "Sphys = min(Sh, S);   // one mask: baked shadow and characters' shadow joined", s)
    return s
