"""One source for published and enforced calibration."""

import json, re
from pathlib import Path

a = Path(__file__).resolve().parent
task = a.parents[1] / "tasks" / json.loads((a / "seed_spec.json").read_text())["task_id"]
limits = {
    "anatomy_rmse": (0.080, 0.1164),
    "vessel_density": (0.014, 0.018),
    "temporal_change": (0.0378, 0.0494),
    "distal_enhancement": (0.0258, 0.0398),
    "mask_dice_loss": (0.0084, 0.0112),
}
doc = task / "environment/CONTRACT.md"
verifier = task / "tests/run_verifier.py"
s = verifier.read_text()
lines = doc.read_text().splitlines()
for i, (key, (p, w)) in enumerate(limits.items()):
    s, n = re.subn(
        rf'^    "{key}": .*$', f'    "{key}": {{"pooled": {p}, "worst": {w}}},', s, flags=re.M
    )
    assert n == 1
    j = lines.index("|---|---|---:|---:|") + 1 + i
    lines[j] = lines[j].rsplit("|", 3)[0] + f"| {p} | {w} |"
doc.write_text("\n".join(lines) + "\n")
verifier.write_text(s)
