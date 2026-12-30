"""Generate the private evidence tables from complete verifier output."""

from pathlib import Path
import json
import hashlib

root = Path(__file__).resolve().parent
spec = json.loads((root / "seed_spec.json").read_text())
logs = root / "repair"
task = root.parents[1] / "tasks" / spec["task_id"]
for l in (logs / "solution.sha256").read_text().splitlines():
    digest, name = l.split()
    assert hashlib.sha256((task / name).read_bytes()).hexdigest() == digest
runs = ["dev1", "dev2", "stress1", "stress2", "confirmation1", "confirmation2"]
controls = ["nop", "standalone_bypass", "decoupled_or_static", "strong_competent_baseline"]


def read(name):
    return json.loads((logs / (name + ".json")).read_text())


results = {n: read(n) for n in runs + controls}
dev, stress = results["dev1"], results["stress1"]
axes = list(dev["summary"])


def scores(d):
    return [case["metrics"] for case in d["cases"] if "metrics" in case]


def regimes(d):
    return {k: v["regime_means"] for k, v in d["families"].items() if "regime_means" in v}


strong = results[controls[-1]]


def fails(values):
    return [k for k in axes if values[k] > dev["summary"][k]["worst_ceiling"]]


failed = sum(len(fails(v)) >= 2 for v in regimes(strong).values())
assert failed >= 4 and len(axes) == 5 and len(regimes(strong)) == 12
for n, d in results.items():
    assert d["counts"]["total"] == 79 and d["reward"] == float(n in runs)
    if n in runs:
        assert d["counts"]["pass"] == 79 and d["timing"]["total_sec"] <= 120
        assert len(scores(d)) == 60
for name in ("dev", "stress", "confirmation"):
    first, second = results[name + "1"], results[name + "2"]
    assert scores(first) == scores(second) and first["summary"] == second["summary"]
for n in controls[2:]:
    assert len(scores(results[n])) == 60
lines = []
add = lines.append
add("""# Role A repair evidence

## System and scope

The executable problem inverts the paper's angiographic synthesis engine. The starter keeps the actual tree traversal and time-dependent contrast classes in bolus_simulation.py and the calibrated subtraction operator in inference.py. The solution installer replaces only the two extension regions. Each sequence goes through predict_sequence, estimate and the supplied transport fit. At the recovered state, render calls propagate, both tree sweeps and GammaVariate.sample, projects the concentrations, resamples both layers and computes the boosted positive contrast residual. The verifier checks the protected source prefixes, probes the forward operators, intercepts the fit callable and independently renders the returned physical state. The verifier and candidate share a Python process. Its API checks do not provide a security sandbox.

Each of 12 regimes contains five 24-frame studies on an 80 × 80 detector. Each tree has 106 nodes and 15 branch factors. The independent phantom generator integrates subvoxel ownership through depth before detector blur, including overlapping branches and missing terminal response. Accuracy depends on shared travel times, the last arrival controlling dispersion, and consistent motion across both high and low contrast frames. All studies are synthetic. This tests transport and continuous contrast extraction without training the paper's neural network or making any clinical claim.

## Repairs

* Both motion models include a free intercept. Anatomy deformation includes the respiratory fundamental and its second harmonic. Translation retains the fundamental. Frame-specific image curvature and detector variance determine how strongly a displacement is pulled toward its phase estimate. The final registration uses the full bilinear gradients with nearest-edge extension and a robust scatter fit. Only the broad scatter component is temporally smoothed.
* Device detection votes over the full half-circle and several curvature hypotheses. The fit estimates subpixel center, curvature, thickness, attenuation and finite support. It alternates subtraction of overlapping devices with vessel and scatter refinement. Splitting along-line samples over adjacent bins prevents half-pixel ties from erasing axis-aligned shadows.
* Joint kinetic and shift updates eliminate the frame translation blocks from the normal equations. Alternative last-arriving leaves are tested against the shared dispersion constraint. Rechecking absolute translation on cleaned radiographs limits drift during washout. No test data, seed, regime or truth is available to the estimator through its inputs.
* The public contract makes the nuisance variation and verification tolerances explicit. Only the ceiling constants changed in the independent verifier. No regime, input, metric, physical limit or integrity check was removed.

## Docker verification

The CPU implementation runs offline on native ARM64 using the authorized imaging base with no GPU slot. Each manual run uses the private docker wrapper with two CPUs, thread caps of two, no network, automatic removal and a 3 GiB memory limit. The oracle limits BLAS to one thread inside its small solves. A development trial under concurrent host load took 124.55 s before this change. Times below include generation and scoring. They do not affect the accuracy score. The timeout is 600 s.

Build environment with the assigned dev tag, then run ./gates from this directory. The native check is ./harbor_gate. Use a fresh jobs directory for a rerun. Execute python3 report.py to validate the logs and regenerate this report. The development entry point is tests/test.sh. For stress, run invokes the same evaluate.main with only the master seed changed from 20260517 to 794985795. The separate 26309841 stream was used for development.

An earlier stress run at 816490721 exposed weak tracking at integer boundaries. That stream became a regression test. A second run at 493862014 exposed slow convergence on early contrast. Continuing the kinetic solve while its predictions are still changing reduced the affected distal error from 0.1742 to 0.0391. Another early-contrast view on 940631825 exposed a subpixel tracking error during a jump. Searching the full shift box with interpolated template energy reduced its temporal error from 0.2612 to 0.0412. These findings were addressed before drawing 794985795. The first pass on that seed cleared the preliminary limits. It was subsequently used for scatter smoothing validation and ceiling calibration.

The independent confirmation stream 183184188 was drawn after freezing the final solver and preliminary limits. It passed all 79 checks on first use. Development headroom for pooled distal enhancement was then only 13.64%. Four ceilings were recalibrated using the observed variation, with no further solver changes. Every final ceiling is tighter than the corresponding original Role B ceiling. On the original study set, anatomy RMSE fell from 2.5195 to 0.09405 and R04 distal error fell from 0.2100 to 0.02758. Confirmation measures generalization of the frozen algorithm. The preliminary and final measurements are retained in repair/preliminary/ and repair/ respectively. All runs use the same generation and scoring code. The frozen solution hashes are in repair/solution.sha256. Each pair reproduced all 300 per-study scores exactly.

| Run | Checks | Reward | Seconds | Timeout multiple | RSS MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|""")
for n, d in results.items():
    sec = d["timing"]["total_sec"]
    peak = int((logs / (n + ".log")).read_text().strip().splitlines()[-1]) / 2**20
    assert peak <= 3072
    add(
        f"| {n} | {d['counts']['pass']}/79 | {d['reward']} | {sec:.3f} | {600 / sec:.2f}× | {d['peak_rss_mib']:.2f} | {peak:.2f} |"
    )
add("""
## Continuous gates

Headroom is 100 × (1 − measured error / ceiling). Each worst score is the maximum of the twelve regime means. The verifier uses unrounded values. Both the development and fresh confirmation runs stay within 18–24% on all ten gates. The additional calibration stream has 27.36% on its worst distal gate. Its pooled distal error remains binding at 23.99%. The per-regime table below distinguishes the streams.

| Axis | Gate | Limit | Dev | Margin | Stress | Margin | Confirmation | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
for ax in axes:
    for k in ["pooled", "worst"]:
        x, y = dev["summary"][ax], stress["summary"][ax]
        limit = x[k + "_ceiling"]
        z = results["confirmation1"]["summary"][ax]
        assert limit == y[k + "_ceiling"] == z[k + "_ceiling"]
        pct = [100 * (1 - result[k] / limit) for result in [x, y, z]]
        assert min(pct) >= 18 and max(pct) <= 28, (ax, k, pct)
        assert max(pct[0], pct[2]) <= 24 and (k == "worst" or max(pct) <= 24)
        for suite in ("dev1", "stress1", "confirmation1"):
            before = json.loads((logs / "preliminary" / (suite + ".json")).read_text())
            assert scores(before) == scores(results[suite])
        add(
            f"| {ax} | {k} | {limit} | {x[k]:.7f} | {pct[0]:.2f}% | {y[k]:.7f} | {pct[1]:.2f}% | {z[k]:.7f} | {pct[2]:.2f}% |"
        )
add("""
## Mandatory checks

For each oracle run the five protected-code checks, three API and determinism checks, sixty study checks, ten score checks and one memory check all passed. Inputs remained unchanged. State bounds are inclusive with no tolerance. Child arrivals are strictly ordered. Concentrations have the specified 1e-10 upper allowance. Determinism and independent render agreement use 1e-9 maximum absolute error. The protected operators have a 1e-12 comparison tolerance. These checks are binary.

## Control results

The starter raises its original exception. The standalone control runs the numerical solver through its own transport module and returns valid state, bypassing the supplied fit. The decoupled control estimates motion of the anatomy but uses a stationary vessel layer and nominal kinetics. The strong control uses robust multiscale registration, free offsets, both respiratory harmonics, Huber weighting, template alignment, subpixel translation with phase and abrupt-shift handling, analytic travel-time derivatives and coupled regularized normal equations in two passes. It treats hardware as outliers. Neither numerical control fails a structural requirement.

| Control | Anatomy | Density | Temporal | Distal | Dice loss |
|---|---:|---:|---:|---:|---:|""")
for n in controls:
    d = results[n]
    add(
        "| "
        + n
        + " | "
        + " | ".join(
            f"{d['summary'][k]['pooled']:.6f} / {d['summary'][k]['worst']:.6f}"
            if d["summary"]
            else "Unscored"
            for k in axes
        )
        + " |"
    )
add(f"""
Each cell gives pooled / worst error. The strong control exceeded at least two worst limits in {failed} of 12 regimes. The following counts use each regime mean against the fixed worst ceilings. The minimum number of exceeded limits was three.
""")
for title, d in [
    ("Development", dev),
    ("Stress", stress),
    ("Confirmation", results["confirmation1"]),
    ("Strong control", strong),
]:
    add(f"""
### {title}

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Exceeded |
|---|---:|---:|---:|---:|---:|---:|""")
    for name, v in regimes(d).items():
        add("| " + name + " | " + " | ".join(f"{v[k]:.6f}" for k in axes) + f" | {len(fails(v))} |")
add("""
## Independent checks

The private physics audit compares both protected renders and the vectorized transport with ground truth at the generating state on 180 studies including the early-contrast regression stream. The separate device test sweeps 24 angles and four perpendicular standard deviations from 0.60 to 1.75 pixels, with straight full-span and curved partial-span examples in noise and a background gradient. The last five study rows give the regression seed, regime number, zero-based study index and five errors in table order.

```text""")
for name in ["physics", "profiles", "cases", "harbor"]:
    add((logs / (name + ".log")).read_text().strip())
add("```")
(root / "A-REPORT.md").write_text("\n".join(lines) + "\n")
status = {k: spec[k] for k in ["task_id", "subdomain", "stack", "repo_url"]}
status.update(
    gpu_required=False,
    commit_sha=spec["head_sha"],
    real_system_mechanisms=[
        "Tree-dependent transit and dispersed contrast enhancement",
        "Supersampled radiographic projection and calibrated residual extraction",
        "Joint respiratory and cardiac registration with independent device shadows",
        "Time-resolved recovery of anatomy, density and distal concentration",
    ],
    wrong_controls_failed=4,
    strong_baseline_failed_regimes=failed,
)
(root / "A-STATUS.json").write_text(json.dumps(dict(status="ready_for_b", **status), indent=2) + "\n")
