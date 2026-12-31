"""Render the handoff after audit.py and image cleanup have succeeded."""

import json
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
summary = json.loads((here / "logs/audit.json").read_text())
status = json.loads((base / "r0/A-STATUS.json").read_text())
data = [(name, summary[name]) for name in ("dev", "fresh")]
margins = [v for _, s in data for k in ("pooled", "maximum") for v in s[k]["margins"]]
worst = max(v for _, s in data for v in s["wall"])
controls = {k: v for k, v in summary.items() if "reward" in v}
assert len(controls) == 6 and not any(s["reward"] for s in controls.values())
lines = [
    "",
    "## Final Docker evidence",
    "",
    "| Suite | Run | Wall seconds | Combined peak MiB | 550 s / wall | Reward |",
    "|---|---:|---:|---:|---:|---:|",
]
for name, results in data:
    for i, (wall, rss) in enumerate(zip(results["wall"], results["peak"]), 1):
        lines.append(
            f"| {name} | {i} | {wall:.3f} | {rss:.1f} | {550 / wall:.2f}× | 1.0 |"
        )
lines.extend(
    [
        "",
        "All four oracle runs passed 41/41. Complete regime vectors were identical between runs of each suite. Times include the full test shell. Runtime ratios use the stricter internal limit.",
        "",
        "| Control | Failed regimes | Wall seconds | Pooled preserve | Repair | Order | Survival | Withdrawal | Reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
)
for name, s in controls.items():
    values = (
        " | ".join(f"{f:.7f}" for f in s["pooled"])
        if "pooled" in s
        else " | ".join(["—"] * 5)
    )
    failed = str(s["failed_regimes"]) + "/6" if "failed_regimes" in s else "—"
    lines.append(f"| {name} | {failed} | {s['wall']:.3f} | {values} | 0.0 |")
lines.extend(
    [
        "",
        "The standalone Cox predictor has no integration hooks. Nop raises the starter exception. Neither reaches numerical scoring.",
    ]
)
r0 = controls["r0_winner"]
if "pooled" not in r0:
    lines.extend(
        [
            "",
            f"The archived winner reached the verifier time guard after {len(r0['recorded_regime_failures'])} recorded accuracy failures. The guard emits a fallback zero. Raw per-regime failures are preserved in the Docker log. No pooled result is inferred from this partial run.",
        ]
    )
else:
    lines.extend(
        [
            "",
            "The archived winner completed the numerical audit and all 24 site calibrations. The failed regime scores and pooled scores establish the discrimination independently of execution time.",
        ]
    )
lines.extend(
    [
        "",
        "## Reproduction and handoff",
        "",
        'Build the task environment with the exact Round 1 tag. From a-controls use `./run oracle dev1` and `./run oracle fresh1 "$PWD/validation"`, then repeat with run labels dev2 and fresh2. Use `./run NAME` for each control. The runner supplies CPU, thread, network, memory and removal flags. The related smoke and independent mathematical checks use `./spot`.',
        "",
        "The final logs and full-precision JSON are under a-controls/logs. The private audit script checks the public hashes, the one-line seed change, deterministic metrics, pooled and worst-regime margins, runtime and all control failures. Development-only logs are separate under pilots. The private solution and tests are hashed in logs/package.sha256. The public eight-file manifest is in PUBLIC-HANDOFF.md. The prior independent B and C reports describe Round 0 only. Round 1 awaits independent Role B evaluation.",
        "",
    ]
)
report = base / "A-REPORT.md"
report.write_text(
    report.read_text().split("\n## Final Docker evidence")[0].rstrip()
    + "\n"
    + "\n".join(lines)
)
status.update(
    round=1,
    status="ready_for_b",
    wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=controls["strong_competent_baseline"][
        "failed_regimes"
    ],
    real_system_mechanisms=[
        "unobserved multi-stream processing versions and case-mix drift",
        "joint technical effects, burst errors and informative missingness",
        "masked attention, branch withdrawal and tied Cox calibration",
    ],
    oracle_rewards=[1.0] * 4,
    dev_seed=30639875,
    fresh_seed=446898091,
    binding_headroom_percent=[round(min(margins), 4), round(max(margins), 4)],
    minimum_runtime_ratio=round(550 / worst, 3),
    control_rewards={k: v["reward"] for k, v in controls.items()},
    evidence="a-controls/logs/audit.json",
    r0_winner_accuracy_failures=len(r0["recorded_regime_failures"]),
    r0_winner_full_metrics="pooled" in r0,
)
(base / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
