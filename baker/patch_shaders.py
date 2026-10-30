"""Brings already baked shaders up to the current templates.

Kept under this name for the GUI button and patch_shaders.bat; the work is
done by rebuild_shaders.py: every baked shader is written again from the
template with the bake's numbers read back from it (no partial patching).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rebuild_shaders  # noqa: E402

if __name__ == "__main__":
    rebuild_shaders.main()
