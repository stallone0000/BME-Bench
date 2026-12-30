"""Recompute all locks, negative-control failures and replay equality from Docker results."""

from pathlib import Path
import ast, collections, hashlib, json, math, re

a = Path(__file__).resolve().parent
e = a / "r1-evidence"
t = a.parents[1] / "tasks" / a.name
controls = [
    "r0_winner",
    "strong_competent_baseline",
    "decoupled_or_static",
    "standalone_bypass",
    "nop",
    "r0_replanned",
    "mean_only",
]
runs = ["devA", "devB", "fresh1", "fresh2", "holdout"]
for line in (e / "frozen.sha256").read_text().splitlines():
    h, p = line.split()
    assert hashlib.sha256((a.parents[1] / p).read_bytes()).hexdigest() == h, p
for line in (e / "controls.sha256").read_text().splitlines():
    digest, path = line.split()
    assert hashlib.sha256((a / path).read_bytes()).hexdigest() == digest
assert (e / "platform.txt").read_text().strip() == "linux/arm64 " + (
    e / "image.txt"
).read_text().strip()
for fault in ["prefix", "nan", "shape"]:
    assert fault + " 0.0" in (e / "faults.log").read_text().splitlines()
contract = (t / "environment/CONTRACT.md").read_text()
limits = {}
for line in contract.splitlines():
    cells = [v.strip() for v in line.split("|")]
    if len(cells) == 6 and cells[3].startswith("0."):
        limits[cells[1].lower()] = (float(cells[3]), float(cells[4]))
expr = ast.parse((t / "tests/metrics.py").read_text()).body[1].value
assert len(limits) == 6 and limits == {
    v.arg: ast.literal_eval(v.value) for v in expr.keywords
}
base = (t / "tests/fields.py").read_text()
seed = (e / "seed.txt").read_text().strip()
assert (e / "fresh.py").read_text() == base.replace("SEED = 903712", "SEED = " + seed)
assert (e / "preliminary/fresh.py").read_text() == base.replace(
    "SEED = 903712", "SEED = 1551497281"
)
archived = json.loads((e / "archived.json").read_text())
trial = Path(
    json.loads((a / "HARBOR-SOL62M-R0.json").read_text())["attempts"][0]["trial_dir"]
)
record = json.loads((trial / "verifier/results.json").read_text())
assert archived["cases"] == record["cases"] and archived["metrics"] == record["metrics"]
assert archived["counts"]["pass"] == 12 and archived["complete"]
assert (e / "archived.log").read_text().strip().endswith("reward 1.0")
assert (trial / "verifier/reward.txt").read_text().strip() == "1.0"


def read(name):
    log = (e / (name + ".log")).read_text()
    result = json.loads((e / (name + ".json")).read_text())
    assert result["complete"] and len(result["cases"]) == 12
    assert all(len(row["stats"]["daily"]) == 5 for row in result["cases"])
    assert log.count("Interface OK") == 2
    ok = name in runs
    assert float(re.search(r"^reward (.*)$", log, re.M)[1]) == float(ok)
    assert result["counts"]["pass"] == sum(row["pass"] for row in result["cases"])
    if ok:
        assert result["counts"]["pass"] == 12
    if not ok:
        assert result["counts"]["fail"] > 0
    result["seconds"] = float(re.search(r"^elapsed_ms (.*)$", log, re.M)[1]) / 1000
    assert result["peak_rss_bytes"] <= 3 * 1024**3
    if ok:
        assert result["seconds"] <= 548 / 4
    local = collections.Counter()
    families = set()
    for row in result["cases"]:
        local_errors = [s for s in row["errors"] if not s.startswith("pooled_")]
        local.update(local_errors)
        if local_errors:
            families.add(row["family"])
        for key, v in row["metrics"].items():
            assert math.isfinite(v) and (key in row["errors"]) == (v > limits[key][1])
    for key, (mean, maximum) in result["metrics"].items():
        values = [r["metrics"][key] for r in result["cases"]]
        assert math.isclose(mean, sum(values) / 12, abs_tol=1e-15, rel_tol=0)
        assert max(values) == maximum
        assert all(
            ("pooled_" + key in r["errors"]) == (mean > limits[key][0])
            for r in result["cases"]
        )
    if name == "r0_winner":
        assert all(
            local[key] == 12
            for key in ("windows", "floor", "coverage", "delivery", "target")
        )
    if name == "strong_competent_baseline":
        for key in limits.keys() - {"target"}:
            assert all(
                val <= cap for val, cap in zip(result["metrics"][key], limits[key])
            )
        assert len(families) >= 4 and local["target"] == 12 and not local["windows"]
    if name == "r0_replanned":
        assert local["delivery"] == 12 and set(local) == {"fields", "delivery"}
    if name == "mean_only":
        assert set(local) == {
            "full_hot1",
            "full_hot2",
            "compressed_hot1",
            "compressed_hot2",
        }
        assert not any(
            code.startswith("pooled_")
            for row in result["cases"]
            for code in row["errors"]
        )
    if name in ("nop", "standalone_bypass"):
        assert local["zero_dose"] == 12
    assert len(result["metrics"]) == (5 if name in ("nop", "standalone_bypass") else 6)
    result["local"] = local
    result["failed_regimes"] = len(families)
    return result


results = {name: read(name) for name in runs + controls}
for left, right in [("devA", "devB"), ("fresh1", "fresh2")]:
    for k in ["cases", "families", "counts", "metrics"]:
        assert results[left][k] == results[right][k], (left, right, k)
assert (
    results["holdout"]["cases"]
    == json.loads((e / "preliminary/fresh1.json").read_text())["cases"]
)
assert results["nop"]["cases"] == results["standalone_bypass"]["cases"]
margins = []
lines = [
    "## Oracle replays",
    "",
    "| Run | Reward | Seconds | Sampled peak MiB | 548 s / elapsed |",
    "|---|---:|---:|---:|---:|",
]
for name in runs:
    r = results[name]
    lines.append(
        f"| {name} | 1.0 | {r['seconds']:.3f} | {r['peak_rss_bytes'] / 2**20:.2f} | {548 / r['seconds']:.2f}× |"
    )
lines += [
    "",
    "## Continuous gates",
    "",
    "Each cell gives the measured value and remaining percentage of the limit. The individual gate uses the largest case in any regime.",
    "",
    "| Axis | Gate | Limit | Development | Fresh validation | First validation replay |",
    "|---|---|---:|---:|---:|---:|",
]
for key, lim in limits.items():
    for j, bound in enumerate(lim):
        cells = []
        for name in ("devA", "fresh1", "holdout"):
            val = results[name]["metrics"][key][j]
            margin = 100 * (1 - val / bound)
            assert 15 <= margin <= 24, (key, j, name, margin)
            margins.append(margin)
            cells.append(f"{val:.8f} ({margin:.2f}%)")
        lines.append(
            f"| {key} | {['pooled', 'maximum'][j]} | {bound} | "
            + " | ".join(cells)
            + " |"
        )
lines += [
    "",
    "## Physical checks",
    "",
    "| Suite | Lowest target D | Lowest V95 | Highest fraction peak | Largest organ means | Largest biological tails | Stored coefficients / dense |",
    "|---|---:|---:|---:|---|---|---|",
]
for name in ["devA", "fresh1", "holdout"]:
    cases = results[name]["cases"]
    stats = [r["stats"] for r in cases]
    storage = [r["storage"] for r in cases]

    def pair(j):
        return " / ".join(
            f"{max(s[p + str(k)][j] for s in stats for p in ['full', 'compressed']):.6f}"
            for k in [1, 2]
        )

    lines.append(
        f"| {name} | {min(s['floor'] for s in stats):.6f} | {min(s['coverage'] for s in stats):.6f} | {max(s['peak'] for s in stats):.6f} | {pair(0)} | {pair(1)} | {min(storage):.2%}–{max(storage):.2%} |"
    )
lines += [
    "",
    "Organ summaries take the worse path across both predicted and full doses. Storage counts real coefficients, excluding CSR indices.",
    "",
    "## Mechanical controls",
    "",
    "Every control completed 12 courses and returned reward 0.0. Regimes and issue counts below exclude pooled failures. Each listed issue is counted at most once per course.",
    "",
    "| Control | Failed courses incl. pooled | Local failing regimes | Local issues and course counts |",
    "|---|---:|---:|---|",
]
for name in controls:
    r = results[name]
    lines.append(
        f"| {name} | {r['counts']['fail']}/12 | {r['failed_regimes']}/6 | "
        + ", ".join(f"{k} {v}" for k, v in r["local"].items())
        + " |"
    )
    print(name, r["local"])
lines += [
    "",
    "| Control | Pooled kernel | Fields | Sensitivity | Delivery | Target | Burden |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for name in controls:
    m = results[name]["metrics"]
    lines.append(
        f"| {name} | "
        + " | ".join(f"{m[k][0]:.7f}" if k in m else "undefined" for k in limits)
        + " |"
    )
(e / "tables.md").write_text("\n".join(lines) + "\n")
status = json.loads((a / "round0/A-STATUS.json").read_text())
status.update(
    round=1,
    status="ready_for_b",
    real_system_mechanisms=[
        "fixed-support sparse plus low-rank photon dose calibration",
        "causal multi-fraction registered field delivery and irreversible dose feedback",
        "sliding-window fluence feasibility and volume-weighted biological dose tails",
        "field-resolved dose QA and volume-moment adjoint sensitivity",
    ],
    wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=results[controls[1]]["failed_regimes"],
    oracle_rewards={name: 1.0 for name in runs},
    control_rewards={name: 0.0 for name in controls},
    validation_seed=int(seed),
    dev_seed=903712,
    r0_archived_reward=1.0,
    r0_winner_reward=0.0,
    oracle_deterministic=True,
    image=(e / "image.txt").read_text().strip(),
    headroom_percent=[min(margins), max(margins)],
    runtime_factor=548 / max(results[name]["seconds"] for name in runs),
)
(e / "verified-status.json").write_text(json.dumps(status, indent=2) + "\n")
print(min(margins), max(margins), status["runtime_factor"])
