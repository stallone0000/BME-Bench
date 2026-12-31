"""Commit all inputs prior to drawing an independent challenge cohort."""

import secrets
from hashlib import sha256
from pathlib import Path

home = Path(__file__).resolve().parent
root = home.parents[1] / "tasks" / home.name
manifest = "".join(
    f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n"
    for p in sorted(root.rglob("*"))
    if p.is_file()
)
with (home / "repair/holdout.seed").open("x") as seed:
    (home / "final-freeze.sha256").write_text(manifest)
    seed.write(str(100000000 + secrets.randbelow(900000000)) + "\n")
