"""Transcript item 67 dumps both files, followed by one final local edit."""

from pathlib import Path
import hashlib, json, shlex, subprocess

root = Path(__file__).resolve().parents[1]
trial = (
    root.parents[1]
    / "synth/harbor-jobs/bme-sol-bme-191-miccai-wavedit-d-r1-a1-1798616912/bme-191-miccai-wavedit-distribut__RsV6427"
)
log = trial / "agent/codex.txt"
items = [json.loads(l).get("item", {}) for l in log.read_text().splitlines() if l.startswith("{")]
items = {i["id"]: i for i in items if i.get("status") == "completed"}
dump = items["item_67"]["aggregated_output"]
folder = root / "a-controls/r1_winner"
s, obj = dump.split('"""Spatial Gaussian', 1)
obj = '"""Spatial Gaussian' + obj.split("total 68\n")[0]
assert (len(s), len(obj)) == (9715, 211)
(folder / "sampling.py").write_text(s)
(folder / "objective.py").write_text(obj)
edit = shlex.split(items["item_70"]["command"])[2].split("'PY'\n")[1].split("\nPY\n")[0]
# Inspected final string replacements on sampling.py only.
subprocess.run(["python3", "-c", edit], cwd=folder, check=True)
print("trial", trial.name, "reward", (trial / "verifier/reward.txt").read_text().strip())
data = json.loads((trial / "verifier/results.json").read_text())
for path in [log, folder / "sampling.py", folder / "objective.py"]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(digest, path.name)
    if path.suffix == ".py":
        assert (
            next(c for c in data["cases"] if c["name"] == "modified_" + path.name)["details"][
                "actual_sha256"
            ]
            == digest
        )
