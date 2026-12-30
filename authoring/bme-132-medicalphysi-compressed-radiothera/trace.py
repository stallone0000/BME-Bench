"""Verify the winning source reconstruction against the original command record."""

from pathlib import Path
import hashlib, json, shlex, shutil, subprocess, tempfile

a = Path(__file__).resolve().parent
base = a.parents[1]
trial = (
    base
    / "synth/harbor-jobs/bme-sol-bme-132-medicalphysi-com-r0-a1-1798578939/bme-132-medicalphysi-compressed__bhbcq7b"
)
log = trial / "agent/codex.txt"
assert (
    hashlib.sha256(log.read_bytes()).hexdigest()
    == "08fb1464f23f5b892a1cd8044729624fd01a2386beec1d42d94fb201011b65f8"
)
items = {}
for line in log.read_text().splitlines():
    if not line.startswith("{"):
        continue
    entry = json.loads(line)
    if entry["type"] == "item.completed" and "command" in entry["item"]:
        item = entry["item"]
        items[item["id"]] = shlex.split(item["command"])[-1]
# Inclusive last lines of complete here-documents that edited engine sources.
edits = [
    (12, 179),
    (14, 196),
    (16, 6),
    (32, 205),
    (34, 250),
    (46, 40),
    (48, 120),
    (51, 38),
    (59, 29),
    (66, 31),
    (69, 19),
    (71, 28),
    (76, 25),
]
script = "".join(
    "".join(items[f"item_{key}"].splitlines(keepends=True)[:stop]) + "\n"
    for key, stop in edits
)
digest = hashlib.sha256(script.encode()).hexdigest()
if digest != "6abb1e7e821aa4cecce8ef407ebb24e94d1713ab45f3d1c7fdee3b86fae51413":
    raise ValueError("Unexpected edit script")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "engine"
    shutil.copytree(
        base / "easy-pool" / (a.name + "__round-0") / "environment/engine", root
    )
    subprocess.run(["bash", "-e"], input=script, text=True, cwd=tmp, check=True)
    saved = a / "a-controls/r0_winner/engine"
    assert {f.name for f in saved.iterdir()} == {f.name for f in root.iterdir()}
    for f in sorted(root.iterdir()):
        assert f.read_bytes() == (saved / f.name).read_bytes()
        print(hashlib.sha256(f.read_bytes()).hexdigest(), f.name)
