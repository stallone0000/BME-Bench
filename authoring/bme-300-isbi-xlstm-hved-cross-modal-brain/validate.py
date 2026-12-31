import hashlib
import json
import re
from pathlib import Path

from summary import caps, load, margins

home = Path(__file__).resolve().parent
task = home.parents[1] / "tasks" / home.name
for line in (home / "final-freeze.sha256").read_text().splitlines():
    digest, path = line.split("  ")
    assert hashlib.sha256((task / path).read_bytes()).hexdigest() == digest, path
contract = (task / "environment/CONTRACT.md").read_text()
limits = re.findall(
    r"^\| (?:\w+ (?:Dice loss|RMSE)) \| ([0-9.]+) \| ([0-9.]+) \|$", contract, re.M
)
assert [float(y) for x in zip(*limits) for y in x] == caps(load("dev1"))
for name in ("dev1", "dev2", "blind1", "blind2"):
    d = load(name)
    assert all(18 <= m <= 24 for m in margins(d)), (name, margins(d))
    assert d["reward"] == 1 and d["counts"]["pass"] == 120
    assert sum(row["safety_pass"] for row in d["metrics"]["regimes"].values()) == 596
    assert d["timing"]["wall_sec"] <= 120 and d["timing"]["peak_rss_mib"] <= 3072
for name in [
    "nop",
    "standalone_bypass",
    "decoupled_or_static",
    "strong_competent_baseline",
]:
    d = load(name)
    assert d["reward"] == 0 and d["counts"]["total"] == 120
strong = load("strong_competent_baseline")
assert strong["families"]["F01_integrity_and_antibypass"]["passed"]
m = strong["metrics"]
n = sum(
    sum(row[k] > cap for k, cap in m["max_regime_ceilings"].items()) >= 2
    for row in m["regimes"].values()
)
assert n >= 4
for agent, base in [("oracle", "dev1"), ("nop", "nop")]:
    d = json.loads((home / "repair" / f"harbor-{agent}.json").read_text())
    assert d["metrics"] == load(base)["metrics"] and d["reward"] == load(base)["reward"]
    assert d["timing"]["wall_sec"] <= 120
spec = json.loads((home / "seed_spec.json").read_text())
status = dict(
    status="ready_for_b",
    task_id=home.name,
    subdomain=spec["subdomain"],
    stack=spec["stack"],
    gpu_required=False,
    repo_url=spec["repo_url"],
    commit_sha=spec["head_sha"],
    real_system_mechanisms=[
        "heteromodal Gaussian posterior fusion",
        "bidirectional stabilized matrix memory on 3D spatial lines",
        "paired spatial and channel gating",
        "joint receive calibration, circular ghost suppression and partial-volume inference",
    ],
    wrong_controls_failed=4,
    strong_baseline_failed_regimes=n,
)
(home / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
