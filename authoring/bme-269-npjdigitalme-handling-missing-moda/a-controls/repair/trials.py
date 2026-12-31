"""Register three independent 32-center holdout panels after fixing the algorithm and caps."""

from pathlib import Path
from subprocess import run
import hashlib, json, sys

root = Path(__file__).resolve().parent
a = root.parents[1]
t = a.parents[1] / "tasks" / a.name


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


inputs = sorted(p for p in t.rglob("*") if p.is_file())
snapshot = {str(p.relative_to(t)): digest(p) for p in inputs}
out = root / "release"
out.mkdir()
(out / "frozen.json").write_text(json.dumps(snapshot, indent=2) + "\n")
for block in range(1, 4):
    run([sys.executable, root / "reseed.py", t / "tests", out / str(block)], check=True)
