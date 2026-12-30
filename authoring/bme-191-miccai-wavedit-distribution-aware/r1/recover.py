"""Recover from the archived command transcript and final patch."""

from pathlib import Path
import json, shlex, subprocess

a = Path(__file__).resolve().parents[1]
agent = next(
    (a.parents[1] / "synth/harbor-jobs/bme-sol-bme-191-miccai-wavedit-d-r0-a1-1798611664").glob(
        "*/agent"
    )
)
dest = a / "a-controls/r0_winner"
items = [
    json.loads(l).get("item", {})
    for l in (agent / "codex.txt").read_text().splitlines()
    if l.startswith("{")
]
items = {i["id"]: i for i in items if i.get("status") == "completed"}


def command(n):
    return shlex.split(items[f"item_{n}"]["command"])[2]


(dest / "objective.py").write_text(command(13).split("'PY'\n", 1)[1].split("\nPY\n")[0] + "\n")
(dest / "sampling.py").write_text(items["item_46"]["aggregated_output"])
# item 49 is a local string edit, reviewed before replay.
subprocess.run(
    ["python3", "-c", command(49).split("'PY'\n", 1)[1].split("\nPY\n")[0]], cwd=dest, check=True
)
patch = next(
    json.loads(l)["payload"]["input"]
    for l in next((agent / "sessions").rglob("*.jsonl")).read_text().splitlines()
    if "*** Update File: /workspace/sampling.py" in l
)
body = json.JSONDecoder().raw_decode(patch.split("apply_patch(", 1)[1])[0]
p = dest / "sampling.py"
s = p.read_text()
for block in body.split("@@\n")[1:]:
    old, new = [
        "".join(line[1:] for line in block.splitlines(keepends=True) if line.startswith(prefix))
        for prefix in "-+"
    ]
    assert s.count(old) == 1
    s = s.replace(old, new)
p.write_text(s)
print(items["item_57"]["aggregated_output"])
