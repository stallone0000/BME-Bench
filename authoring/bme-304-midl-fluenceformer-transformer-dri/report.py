from summarize import *
from pathlib import Path
import json

controls = [
    "nop",
    "standalone_bypass",
    "decoupled_or_static",
    "strong_competent_baseline",
]
suites = ["dev", "stress"]


def record(name):
    file = path / (name + ".log")
    r = read(file)
    for line in file.read_text().splitlines():
        if line.split()[0] in ("seconds", "reward", "peak"):
            k, v = line.split()
            r[k] = float(v)
    return r


allruns = {
    n: record(n) for n in controls + [s + "-" + str(i) for s in suites for i in [1, 2]]
}
seed = json.loads((path / "seed_spec.json").read_text())
r1, r2 = (allruns[s + "-1"] for s in suites)
assert all(allruns[k]["reward"] == 0 for k in controls)
for s in suites:
    f, g = allruns[s + "-1"], allruns[s + "-2"]
    assert f["reward"] == g["reward"] == 1
    for k in ["pooled", "regimes", "safety", "sha256"]:
        assert f[k] == g[k]
assert all(v["peak"] < 3 * 2**30 and v["seconds"] < 120 for v in allruns.values())
strong = allruns[controls[-1]]
two = [j + 1 for j, cols in enumerate(fails(strong)) if len(cols) >= 2]
assert len(two) >= 4
labels = ["Field", "Gradient", "Structure", "Energy", "Dose", "Target distribution"]
body = """# Role A verification

## Decision and scope

Ready for independent review. This is a deterministic extension of the released nine-field prediction and assignment path for prostate IMRT. See PROVENANCE.md for the paper, pin and discrepancies. The seed suggested GPU. The ARM64 base provides all required CPU kernels, so no GPU reservation, network access, extra packages or compose file were needed. No B or C repair reports were present.

## System under test

The original alignment takes ground truth at inference. In this benchmark that argument is unavailable. A solver must change the in-tree recovery hook. Each three-dimensional synthetic pelvis includes a target, rectum, bladder, hips and varying density. At each of nine angles, the simulator integrates incoming radiological depth, uses a finite lateral beam spot and forms a sparse dose matrix. A hidden plan starts with patient-specific modulation and organ avoidance. Projected adjustments trade target uniformity against spill and organ exposure. The plan is scaled to unit mean target dose. Independent noisy, incomplete dose observations represent stage one. Detached beam drafts suffer permutation, polarity changes, multiplicative gain and tilt, noise, impulse errors and detector loss. The 12 joint profiles in tests/phantom.py vary offset, pelvic size, gas, bone density, organ penalty, angular jitter, modulation, dose error, impulsive corruption, sampling and draft calibration. Each has 12 anatomies. No patient data or proprietary dose engine are used. Numerical safety checks apply only to the phantom.

For every case, the frozen evaluator runs the adapted upstream encoding and batched inference in predict.py and the reduced upstream encoder, attention block and decoder in network.py. Nine nonnegative initial fields enter the inverse problem. The 23,225 weights are a flat little-endian float32 vector, fitted once with fit.py on 96 separate training phantoms starting at 33867. The small attention bottleneck is connected explicitly. Training used the upstream four-term loss with weights 1, 0.5, 0.3, 0.2. No training occurs in verification. The original correlation implementation also runs in the independent scorer. Frozen hashes are checked before dispatch. The worker receives only the CSR operator and observable arrays over a binary stream. It returns field samples to a different process that recomputes the complete dose. This separation prevents accidental label access, with no claim of privilege isolation inside a shared root container.

The reference replaces oracle assignment with robust angular association over both lateral orientations. It estimates field and calibration variables together using iteratively reweighted dose residuals, aperture-aware curvature, a nominal prior and locally eliminated gain planes. It revisits assignment as the dose fit changes, enforces positive field support and reconciles the prescription. Pixel, derivative, shape, energy, dose and target quantile errors compete. The two-lock evaluation also has a per-case maximum of two absolute dose-volume deviations. No label alignment after inference is allowed.

## Reproduction

Harbor 0.28.0 loaded the final task and validated its configuration. The starter and installed reference both passed smoke.py on aarch64. Build the environment with the exact development tag in run.sh. From this directory use ./run.sh oracle dev and ./run.sh oracle stress. Replace oracle with a control name for the development controls. The private stress verifier differs only in the starting seed. The primary suite starts at 831012. Stress starts at 340789221, disjoint from fitting, development and calibration pilots. The controls and oracle were run in disposable containers with networking disabled, two CPUs, all four requested thread limits and a 3 GiB cgroup ceiling. Each record logs the elapsed evaluation in seconds after imports and the total container memory peak from cgroup v2. The 600 s Harbor timeout includes imports. Repeated field digests cover all C-order float64 return bytes in case order.

| Run | Reward | Evaluation s | Peak MiB |
|---|---:|---:|---:|
"""
for name, r in allruns.items():
    body += (
        f"| {name} | {r['reward']} | {r['seconds']:.3f} | {r['peak'] / 2**20:.2f} |\n"
    )
for s in suites:
    r = allruns[s + "-1"]
    body += f"\n{s} repeated SHA-256 `{r['sha256']}`\n"
body += """
## Oracle margins

Headroom is 100 × (ceiling − measured error) / ceiling. Worst denotes the largest regime mean on that metric across all twelve profiles. Safety denotes the maximum over both end points and all cases. Limits apply to unrounded values.

| Lock | Ceiling | Dev | Dev margin | Stress | Stress margin |
|---|---:|---:|---:|---:|---:|
"""


def row(label, lim, x, y):
    p, q = 100 - 100 * x / lim, 100 - 100 * y / lim
    assert 15 <= p <= 24 and 15 <= q <= 24, (label, p, q)
    return f"| {label} | {lim:g} | {x:.8f} | {p:.2f}% | {y:.8f} | {q:.2f}% |\n"


for lock, caps, xs, ys in [
    ("Pooled", pool, r1["pooled"], r2["pooled"]),
    ("Worst", worst, peaks(r1), peaks(r2)),
]:
    for name, l, x, y in zip(labels, caps, xs, ys):
        body += row(lock + " " + name, l, x, y)
body += row("Safety", safety[0], max(r1["safety"]), max(r2["safety"]))
body += f"""
Each oracle run passed 144/144 field validity and safety checks, 12/12 regime locks and 6/6 pooled checks. No violations are allowed. Maximum absolute D95 and D2 errors were {r1["safety"][0]:.8f} and {r1["safety"][1]:.8f} on development, {r2["safety"][0]:.8f} and {r2["safety"][1]:.8f} on stress.

## Discrimination

The untouched predictor is a learned nominal estimate. The standalone control installs the complete reference as a separate module and exercises its mock interface, leaving the original inference path alone. The static control uses a two-orientation least-squares gain fit, one-to-one assignment, nominal filling, median smoothing and prescription scaling. The strong control uses a calibrated field-dependent noise model, dose and draft Huber reweighting, separate axial and lateral second differences, aperture-dependent prior variance, repeated affine gain fits for both orientations, linear assignment, iterative sparse solves and target rescaling. Its better pooled energy than the reference illustrates the competing objectives.

| Control | Field | Gradient | Structure | Energy | Dose | Target distribution | Regimes failing ≥1 | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for name in controls:
    r = allruns[name]
    miss = fails(r)
    body += (
        f"| {name} | "
        + " | ".join(f"{v:.8f}" for v in r["pooled"])
        + f" | {sum(bool(m) for m in miss)} | {sum(len(m) >= 2 for m in miss)} | {r['reward']} |\n"
    )
body += f"""
The strong baseline fails both gradient and target distribution limits in profiles {", ".join(map(str, two))} (one-based). It fails the target distribution lock in all profiles. Exact per-regime observations are retained in the control logs. This is mechanical evidence against the tested methods. No frontier-agent trial was performed in Role A.
"""
(path / "A-REPORT.md").write_text(body)
status = dict(
    status="ready_for_b",
    task_id=seed["task_id"],
    subdomain=seed["subdomain"],
    stack=seed["stack"],
    gpu_required=False,
    repo_url=seed["repo_url"],
    commit_sha=seed["head_sha"],
    real_system_mechanisms=[
        "geometry-conditioned nine-field regression",
        "blind beam association and spatial gain calibration",
        "attenuated pencil-beam dose inversion",
        "beamwise energy and recalculated target/organ dose-volume checks",
    ],
    wrong_controls_failed=4,
    strong_baseline_failed_regimes=len(two),
)
(path / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
