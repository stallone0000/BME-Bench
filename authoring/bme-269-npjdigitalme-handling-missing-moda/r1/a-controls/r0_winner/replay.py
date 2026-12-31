"""Compare the saved edits to the archived trial and independently replay them."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[3]
task = here.parents[1].name
archive = root / "easy-pool" / (task + "__round-0")
trial = (
    root
    / "synth/harbor-jobs/bme-sol-bme-269-npjdigitalme-han-r0-a1-1798700892/bme-269-npjdigitalme-handling-mi__P9YT4sy"
)
trajectory = trial / "agent/trajectory.json"
steps = json.loads(trajectory.read_text())["steps"]
source = steps[30]["observation"]["results"][0]["content"]
mid = json.loads(source.split("Output:", 1)[1])["output"].split("\n.\n..\n")[0] + "\n"
with tempfile.TemporaryDirectory(dir=here) as tmp:
    target = Path(tmp) / "survival.py"
    target.write_bytes((archive / "environment/survival.py").read_bytes())
    for idx in (10, 20, 31, 37):
        body = (
            steps[idx]["tool_calls"][0]["arguments"]["input"]
            .split(chr(96))[1]
            .replace(chr(92) * 2, chr(92))
        )
        change = here / f"change{idx}"
        assert body.startswith(change.read_text())
        subprocess.run(["bash", "-e", str(change)], cwd=tmp, check=True)
        if idx == 20:
            assert target.read_text() == mid
            print(
                "Intermediate file matches the complete source listing in step index 30."
            )
    assert target.read_bytes() == (here / "survival.py").read_bytes()
    print("Final SHA-256", hashlib.sha256(target.read_bytes()).hexdigest())
