"""Helper to patch # BEGIN EDIT .. # END EDIT regions cleanly for Role-B wrong controls."""
from __future__ import annotations
from pathlib import Path

BEGIN = "        # BEGIN EDIT\n"
END = "        # END EDIT\n"

def patch_region(path: Path, body: str) -> None:
    txt = path.read_text(encoding="utf-8")
    i = txt.index(BEGIN) + len(BEGIN)
    j = txt.index(END)
    lines = ["        " + ln if ln.strip() else "" for ln in body.strip("\n").splitlines()]
    new_txt = txt[:i] + "\n".join(lines) + "\n" + txt[j:]
    path.write_text(new_txt, encoding="utf-8")
