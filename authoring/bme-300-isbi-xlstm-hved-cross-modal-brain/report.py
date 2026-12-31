import json
from pathlib import Path

from summary import axes, caps, load, margins

home = Path(__file__).resolve().parent
seed = (home / "repair/holdout.seed").read_text().strip()
runs = ["dev1", "dev2", "blind1", "blind2"]
controls = [
    "nop",
    "standalone_bypass",
    "decoupled_or_static",
    "strong_competent_baseline",
]
rows = {name: load(name) for name in runs + controls}
dev = rows["dev1"]
blind = rows["blind1"]
for name, v in rows.items():
    assert v["counts"]["total"] == 120 and v["reward"] == int(name in runs)
    assert caps(v) == caps(dev)
for which in ("dev", "blind"):
    assert rows[which + "1"]["metrics"] == rows[which + "2"]["metrics"]
for name in runs:
    assert rows[name]["timing"]["wall_sec"] <= 120
    assert rows[name]["timing"]["peak_rss_mib"] <= 3072
axes_names = ["WT", "TC", "ET", "Completion", "Gradient"]
lines = [
    (home / "architecture.md").read_text().strip(),
    "",
    "## Calibration and holdout",
    "",
    f"Development includes B’s original master seed 20260300 and two diagnostic seeds 7563011 and 47913091. The final-freeze.sha256 manifest covers the whole task tree. After freezing, the private authoring script sampled independent master seed {seed}. The container copies the verifier to a temporary layer and varies only its master seed for that run. Each suite uses 192 contrast-enhanced T1, 160 native T1, 32 FLAIR, 80 T2 and 12 per multi-contrast subset. The pooled means give each subset equal weight. The worst column takes its maximum separately for each loss. Headroom is 100 × (1 − loss / ceiling), using unrounded values.",
    "",
    "| Scope | Axis | Ceiling | B seed | Margin | Fresh | Margin | Worst subset B / fresh |",
    "|---|---|---:|---:|---:|---:|---:|---|",
]


def worst(v, i):
    return list(v["metrics"]["worst_regime"].values())[i]["regime"].split("_")[0]


for i, c in enumerate(caps(dev)):
    regime = "—" if i < 5 else f"{worst(dev, i - 5)} / {worst(blind, i - 5)}"
    lines.append(
        f"| {['Pooled', 'Worst'][i // 5]} | {axes_names[i % 5]} | {c} | {axes(dev)[i]:.7f} | {margins(dev)[i]:.2f}% | {axes(blind)[i]:.7f} | {margins(blind)[i]:.2f}% | {regime} |"
    )
lines += [
    "",
    "## Determinism and hard gates",
    "",
    "All regime summaries and floating losses match exactly across the two runs for each seed. Each execution also checks reversed repeat order and independent-process tensor digests. Both verification paths retain 19 integrity checks, 90 regime checks and 11 aggregate checks. The safety column counts exams with valid output, nested masks, all true intersections and normal-tissue false positives within 2%.",
    "",
    "| Run | Reward | Checks | Safety | Maximum FP | Wall seconds | 600 s / wall | Peak RSS MiB |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for name, v in rows.items():
    regimes = v["metrics"]["regimes"].values()
    time = v["timing"]["wall_sec"]
    lines.append(
        f"| {name} | {v['reward']} | {v['counts']['pass']}/120 | {sum(r['safety_pass'] for r in regimes)}/596 | {100 * max(r['max_fp0'] for r in regimes):.3f}% | {time:.3f} | {600 / time:.2f}× | {v['timing']['peak_rss_mib']} |"
    )
lines += [
    "",
    "## Mechanical controls",
    "",
    "The untouched workspace and a detached nearest-signature predictor both leave the required hooks unchanged. Only the fixed engine is scored. Static calibration fits scalar median gain and reuses local evidence for both outputs. The strong classical solver shares the complete receive and ghost correction. It uses regularized Landweber deconvolution, noise-weighted Gaussian tissue costs, contextual evidence, six mean-field Potts iterations, PSF resynthesis and channel gate compensation. It does not alternate tissue updates with the PSF backprojection.",
    "",
    "| Control | Integrity | WT | TC | ET | Completion | Gradient | Regimes failing ≥2 continuous caps |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]


def violations(v):
    m = v["metrics"]
    return {
        name: [
            axis
            for axis, (k, limit) in zip(axes_names, m["max_regime_ceilings"].items())
            if r[k] > limit
        ]
        for name, r in m["regimes"].items()
    }


for name in controls:
    v = rows[name]
    failures = violations(v)
    n = sum(len(a) >= 2 for a in failures.values())
    pooled = " | ".join(f"{x:.6f}" for x in axes(v)[:5])
    lines.append(
        f"| {name} | {v['families']['F01_integrity_and_antibypass']['pass']}/19 | {pooled} | {n}/15 |"
    )
assert n >= 4
lines += [
    "",
    "Strong baseline failures by subset, counting only continuous regime caps",
    "",
]
for name, fail in failures.items():
    if fail:
        lines.append(f"* {name} exceeded {', '.join(fail)}.")
lines.extend(["", "## Native Harbor 0.28.0 and historical regression", ""])
for agent, reference in [("oracle", "dev1"), ("nop", "nop")]:
    native = json.loads((home / "repair" / f"harbor-{agent}.json").read_text())
    job = home.parents[1] / "synth/a-repair-jobs" / f"sql-300-{agent}-{seed}"
    stats = json.loads((job / "result.json").read_text())["stats"]
    assert stats["n_completed_trials"] == 1 and stats["n_errored_trials"] == 0
    assert native["metrics"] == rows[reference]["metrics"]
    lines.append(
        f"* {agent} earned {native['reward']} with {native['counts']['pass']}/120 checks and zero exceptions. Verifier wall time was {native['timing']['wall_sec']} s and peak worker RSS was {native['timing']['peak_rss_mib']} MiB. The complete metric object matches {reference}."
    )
regression = load("regression")
assert regression["reward"] == 1
lines.append(
    f"* Replaying the original 262 cases separately under the revised thresholds earned {regression['reward']} with {regression['counts']['pass']}/120 checks. This regression is outside the final 596-case calibration. Its losses in table order were "
    + ", ".join(f"{x:.6f}" for x in axes(regression))
    + "."
)
lines.extend(
    [
        "",
        "## Reproduction",
        "",
        "From this private directory run build.sh, check.sh, blind.sh and ./run.sh regression regression. Native jobs are archived under synth/a-repair-jobs/sql-300-{oracle,nop}-750847174 and were launched with harbor-check.sh. The run.sh wrapper uses the authorized image tag, --rm, no network, two CPUs, the four two-thread caps, and a 3 GiB memory limit. The frozen seed is recorded in repair/holdout.seed. Raw evidence is in repair/<run>/results.json and reward.txt. Diagnostics from before the freeze used provisional limits. The old B report and archived A report describe the superseded solution. See PUBLIC-HANDOFF.md for public hashes and final-freeze.sha256 for all private and public task hashes.",
    ]
)
(home / "A-REPORT.md").write_text("\n".join(lines) + "\n")
print("strong failures", n)
