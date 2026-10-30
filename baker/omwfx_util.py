import re
def set_uniform(s, name, default=None, static=None):
    """change default / static of uniform_float `name` in omwfx text"""
    m = re.search(r"uniform_float " + name + r" \{\n(.*?)\n\}", s, re.S)
    if not m:
        return s
    body = m.group(1)
    if default is not None:
        body = re.sub(r"default = [-0-9.]+;", f"default = {default};", body)
    if static is not None:
        if "static =" in body:
            body = re.sub(r"static = \w+;", f"static = {'true' if static else 'false'};", body)
        else:
            body = body.replace("    description", f"    static = {'true' if static else 'false'};\n    description", 1)
    return s[:m.start(1)] + body + s[m.end(1):]
