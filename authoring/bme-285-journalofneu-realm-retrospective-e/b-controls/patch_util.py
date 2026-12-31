#!/usr/bin/env python3
"""Helper to apply a suffix patch cleanly below '# EDIT BELOW\\n' inside a container."""
import sys
from pathlib import Path

MARKER = "# EDIT BELOW\n"

def patch_file(path: Path, suffix: str):
    txt = path.read_text(encoding="utf-8")
    assert txt.count(MARKER) == 1
    pre, _ = txt.split(MARKER, 1)
    path.write_text(pre + MARKER + suffix.lstrip("\n"), encoding="utf-8")
