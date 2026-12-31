"""Verify the handoff against the raw final runs without requiring Docker."""

import ast
import hashlib
import json
import math
import re
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
task = base.parents[1] / "tasks" / base.name
logs = here / "logs"
controls = [
    "r0_winner",
    "strong_competent_baseline",
    "decoupled_or_static",
    "standalone_bypass",
    "standalone_predictor",
    "nop",
]
public = re.findall(
    r"^([a-f0-9]{64})  (.+)$", (base / "PUBLIC-HANDOFF.md").read_text(), re.MULTILINE
)
assert len(public) == 8
for sha, path in public:
    assert hashlib.sha256((task / path).read_bytes()).hexdigest() == sha
for file in (task / "tests").iterdir():
    check = (here / "validation" / file.name).read_bytes()
    assert file.read_bytes().replace(b"BASE = 30639875", b"BASE = 446898091") == check
for file in task.rglob("*.py"):
    ast.parse(file.read_bytes())
contract = (task / "environment/CONTRACT.md").read_text()
rows = re.findall(r"^\| (\w+) \| ([.0-9]+) \| ([.0-9]+) \|$", contract, re.MULTILINE)
assert len(rows) == 5
caps = {
    k: [float(row[j]) for row in rows] for j, k in enumerate(["pooled", "maximum"], 1)
}


def read(n):
    d = json.loads((logs / (n + ".json")).read_text())
    log = (logs / (n + ".log")).read_text()
    assert d == json.loads(log[log.index("{") :])
    m, sec = re.search(r"real\s+(\d+)m([0-9.]+)s", log).groups()
    d["wall"] = 60 * int(m) + float(sec)
    return d


def validate(d):
    m = d["metrics"]
    assert [row[0].lower() for row in rows] == m["axes"]
    assert (
        caps["pooled"] == m["pooled_limits"] and caps["maximum"] == m["regime_limits"]
    )
    assert len(m["regimes"]) == 6
    for i in range(5):
        vals = [v[i] for v in m["regimes"].values()]
        assert math.isclose(sum(vals) / 6, m["pooled"][i], abs_tol=1e-14)
        assert max(vals) == m["maximum"][i]
    return sum(
        any(v > lim for v, lim in zip(row, caps["maximum"]))
        for row in m["regimes"].values()
    )


out = {}
for suite in ("dev", "fresh"):
    a, b = [read(suite + i) for i in "12"]
    for d in (a, b):
        assert d["reward"] == 1 and d["counts"] == dict(
            total=41, **{"pass": 41, "fail": 0}
        )
        assert validate(d) == 0 and d["wall"] * 4 <= 550
    assert a["metrics"] == b["metrics"]
    m = a["metrics"]
    out[suite] = {
        "wall": [a["wall"], b["wall"]],
        "peak": [a["peak_mib"], b["peak_mib"]],
    }
    for k, limits in caps.items():
        margins = [100 * (1 - x / lim) for x, lim in zip(m[k], limits)]
        assert all(15 <= v <= 24 for v in margins)
        out[suite][k] = {"values": m[k], "margins": margins}
for name in controls:
    d = read(name)
    assert d["reward"] == 0.0
    obj = out[name] = {"reward": d["reward"], "wall": d["wall"]}
    if d.get("metrics"):
        obj.update(failed_regimes=validate(d), pooled=d["metrics"]["pooled"])
        assert d["families"]["calibration"]["pass"] == 24
        assert d["families"]["integrity"]["pass"] == 2
        assert obj["failed_regimes"] >= 4
    else:
        assert name in ("standalone_predictor", "nop", "r0_winner")
# An accuracy failure is necessary even if a heavily loaded host hits the time guard.
text = (logs / "r0_winner.log").read_text()
bad = re.findall(r"^regime (\w+) fail \[([^\]]+)\]", text, re.MULTILINE)
assert bad and all(
    x > lim for x, lim in zip(map(float, bad[0][1].split()), caps["maximum"])
)
out["r0_winner"]["recorded_regime_failures"] = [name for name, _ in bad]
assert [name for name, _ in bad[:3]] == ["migration", "referral", "archive"]
# Allow a full unit of the last displayed decimal in each contributing regime.
floor = [(sum(float(row.split()[j]) for _, row in bad[:3]) - 3e-8) / 6 for j in (1, 4)]
assert floor[0] > caps["pooled"][1] and floor[1] > caps["pooled"][4]
out["r0_winner"]["first_three_lower_bounds"] = dict(
    zip(("repair", "withdrawal"), floor)
)
assert len(bad) >= 5
lower = [
    (sum(float(row.split()[j]) for _, row in bad[:5]) - 5e-8) / 6 for j in range(5)
]
assert all(value > cap for value, cap in zip(lower, caps["pooled"]))
out["r0_winner"]["first_five_lower_bounds"] = lower
print(json.dumps(out, indent=2))
