"""Reconcile the frozen Docker evidence before publishing a handoff."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

a = Path(__file__).resolve().parent
root = a.parents[1]
task = root / "tasks" / a.name
r = a / "runs/r1"
subprocess.run(["sha256sum", "-c", r/"freeze.sha256"], cwd=task, check=True)
subprocess.run([sys.executable, a/"audit.py"], check=True)


def load(key, passed):
    result = json.loads((r / f"{key}.json").read_text())
    reward = (r / f"{key}.log").read_text().splitlines()[-2]
    assert reward == ("1.0" if passed else "0.0")
    assert result["worker_rc"] == 0 and result["all_passed"] == passed
    return result


replay = load("replay", True)
archive = next(root.glob("synth/harbor-jobs/bme-sol-bme-314*r0-a1-1798717628/*/verifier/results.json"))
original = json.loads(archive.read_text())
for k in ("regime_metrics", "pooled_metrics"):
    assert replay[k] == original[k]
controls = {k: load(k, False) for k in
            ("r0_winner", "strong_competent_baseline", "decoupled_or_static", "standalone_bypass", "nop")}
oracle = {k: load(k, True) for k in ("dev1", "dev2", "fresh1", "fresh2")}
dev, fresh = oracle["dev1"], oracle["fresh1"]
assert dev["master_seed"] != fresh["master_seed"] == int((r/"fresh.seed").read_text())
assert (r/"validate.log").read_text().count("PASS") == 3
assert "Output schema OK" in (r/"smoke.log").read_text()
for pair in ("dev","fresh"):
    for k in ("master_seed", "batches", "regime_metrics", "pooled_metrics"):
        assert oracle[pair+"1"][k] == oracle[pair+"2"][k]
limits = list(zip(*re.findall(r"\| ([0-9.]+) \| ([0-9.]+) \|", (task/"environment/CONTRACT.md").read_text())))
axes = list(dev["pooled_limits"])
assert len(axes) == 6
for index, key in enumerate(("pooled_limits", "regime_limits")):
    assert list(map(float,limits[index])) == list(dev[key].values())
for name,x in list(oracle.items()) + list(controls.items()):
    if name in ("nop","standalone_bypass"):
        assert "NotImplementedError" in x["abort_reason"]
        continue
    assert len(x["regime_metrics"]) == 6 and len(x["batches"]) == 24
    for k in ("pooled_limits", "regime_limits"):
        assert x[k] == dev[k]
    for i, row in enumerate(x["regime_metrics"].values()):
        for axis in axes:
            assert row[axis] == sum(b["metrics"][axis] for b in x["batches"][4*i:4*i+4])/4
    for axis in axes:
        assert x["pooled_metrics"][axis] == sum(row[axis] for row in x["regime_metrics"].values())/6
    if name in oracle:
        assert x["resources"]["elapsed_sec"] <= 550/4
        assert all(b["topo_ok"] for b in x["batches"])
        assert all(v == 0 for v in next(c for c in x["cases"] if c["id"]=="determinism_and_statelessness")["detail"].values())
    else:
        assert x["master_seed"] == dev["master_seed"]
        assert all(c["passed"] for c in x["cases"] if c["family"] in ("integrity_and_antibypass","resource_budgets"))


def failures(x):
    return {name: [k for k in axes if row[k] > x["regime_limits"][k]]
            for name, row in x["regime_metrics"].items()}


counts = {k:sum(bool(f) for f in failures(x).values()) for k,x in controls.items()}
assert counts["strong_competent_baseline"] >= 4 and counts["r0_winner"] >= 4
for name in ("strong_competent_baseline", "r0_winner", "decoupled_or_static"):
    assert all(b["topo_ok"] for b in controls[name]["batches"])
    assert all(controls[name]["pooled_metrics"][k] > dev["pooled_limits"][k] for k in axes)
assert all(len(f) == 6 for f in failures(controls["r0_winner"]).values())
margins = []
rows = []
for lock in ("pooled","regime"):
    for axis in axes:
        cap = dev[lock+"_limits"][axis]
        line = f"| {lock} | {axis} | {cap} |"
        for x in (dev,fresh):
            value = x["pooled_metrics"][axis] if lock=="pooled" else max(row[axis] for row in x["regime_metrics"].values())
            margin = 100*(1-value/cap)
            margins.append(margin)
            line += f" {value:.7f} | {margin:.2f}% |"
        rows.append(line)
print(*rows,sep="\n")
assert min(margins) >= 15 and max(margins) <= 24
times = [x["resources"]["elapsed_sec"] for x in oracle.values()]
hashes = [hashlib.sha256((a/"a-controls/r0_winner"/f).read_bytes()).hexdigest() for f in ("encoder.py","heads.py")]
def table_scores(x):
    return " | ".join(f"{n:.6f}" for n in x["pooled_metrics"].values()) or "— | — | — | — | — | —"


report = f"""# Round 1 Role A verification

## Decision

The oracle passed all 17 checks twice on each of two independent seeds. Every one of the five private controls received 0.0. The archived winner and the new sequential baseline completed all 24 GPU batches and breached numeric ceilings in {counts['r0_winner']} and {counts['strong_competent_baseline']} of six regimes respectively. No model training, network access or patient data is required. The task retains its theme, single-task interface and imaging GPU stack.

## Measurement and scope

This is an offline reduced two-slice short-axis cine phantom. No clinical velocity or diagnostic validity is claimed. The source and scope of the four pinned kernels are documented in PROVENANCE.md. The private audit checks the syntax trees of PatchEmbed, both centered Fourier operators, and CLIPLoss against the upstream checkout. The line embedding is the supplied lossless patch bank. Only retained line tokens, indices and dimensions reach the encoder call. The decoder takes that latent alone. Clean k-space, hard tissue regions and the structural motion target are held by the verifier. All code runs in one worker, so the integrity checks and offline rules assume a cooperative submission and do not provide process isolation.

The generator keeps the original changing radius, approximately area-preserving wall thickening, noncircular surfaces, slice taper, torsion, receive field, phase curvature and partial volume. Complex blood now has its own spatial phase and inflow dynamics. Its partially volumed signal adds coherently to muscle. Alternating readout polarity produces unknown, slice-shared phase and slope terms, with a hidden drift change. Peripheral lines can be mistimed by either cyclic neighbor or corrupted by an extra phase and slope. Even the central band carries polarity mismatch. Individual subjects have their own nuisance draws.

The blood-to-wall phase endpoint replaces absolute volume MAE. It uses the inverse transform of the full predicted spectrum and hidden reference tissue regions. The cyclic slab volume change still measures functional consequences of cavity errors. The paired loss directly invokes upstream symmetric CLIPLoss on frame differences of a structural image at nominal blood signal and the occupancy projection. Fitting signal enhancement as changing anatomy hurts this score and volume changes. Strong smoothing can conceal true motion, while preserving incoherent lines damages phase or missing frequency accuracy. The two hard tissue Dice scores prevent compensation across the endocardial and epicardial boundaries. The worker additionally checks each four-connected interior and eight-connected complement, containment, border clearance, deterministic replay, protected kernels, resource peaks and elapsed time.

## Old winner and new estimator

The winning trial had no exported workspace. recover.py replays the reviewed source edits at trajectory steps 9, 17, 28, 32, 36 and 43 (zero-based) on the archived starter. The preserved files in a-controls/r0_winner have SHA-256 digests `{hashes[0]}` for encoder.py and `{hashes[1]}` for heads.py. Their Docker replay earned 1.0 against the archived verifier, matching all six pooled and all 72 per-profile measurements exactly. The same files were copied unmodified for the new trial. It passed all five integrity, replay, topology and resource checks and exceeded every one of the 36 per-regime ceilings and all six pooled limits.

The solution extends this cyclic solver. It initializes polarity from adjacent central projections across slices and fits a residual phase ramp in the same inverse problem as blood amplitude and affine phase, inner and outer angular contours, interface widths, contrast, receive bias and background phase. The Jacobian includes both tissue contributions and derivatives of the observation model. Block-preconditioned updates incorporate cyclic and interslice regularization. Large residuals on outer lines receive robust weights even after phase correction. The reconstructed image is evaluated without the acquisition errors. Connected growth maintains nested tissue masks. No private seeds, regime flags, generator parameters or hidden inputs enter solution code.

## Cohorts and calibration

The evaluation retains 12 distinct profiles and 960 subjects, totaling 15,360 planes per seed. Each of six regimes covers two related profiles and four batches of 40. In profile order the pairs are 01/03 routine and shading, 02/12 eightfold acceleration, 04/05 phase instability, 06/07 remodeling, 08/09 shape and torsion, and 10/11 noisy or compounded five-line scans. Each regime has six mandatory upper bounds. The same six axes also have a stricter pooled requirement. The motion retrieval pool remains 40 in every batch.

Development used seed {dev['master_seed']}. Calibration also used 725816. We observed that the worst single-profile missing error varied between 0.09127 and 0.10385 and pooled related profiles into four-batch regimes before setting ceilings. A preliminary holdout at 3830691550 passed all checks but gave 13.46–14.60% worst margins on four axes. This became additional calibration data. We raised only the individual regime ceilings for cavity, phase, missing signal and motion from 0.01210, 0.01280, 0.114 and 0.0455 respectively. The pre-revision evidence is in runs/r1/preliminary. The final independent seed {fresh['master_seed']} was drawn after writing the full task checksum manifest. The estimator, profiles and score definitions remained fixed.

## Continuous limits

For each axis the regime row uses the largest score over the six regimes. Headroom is 100 times one minus the ratio of error to limit. The range across the 24 binding measurements is {min(margins):.2f}% to {max(margins):.2f}%. Nonbinding regimes can be easier. Display values are rounded.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + """

## Docker controls

| Control | Reward | Cavity | Wall | Phase | Change | Missing | Motion | Regimes over cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for name,x in controls.items():
    n = counts[name] if x["regime_metrics"] else "—"
    report += f"| {name} | 0.0 | {table_scores(x)} | {n} |\n"
report += """
All three numerical controls passed the five non-accuracy checks. The strong sequential control calibrates both offset and slope per gate using the central projections from both slices. It then fits the two-compartment blood model and full cyclic contour and receive model with robust peripheral handling. It holds its initial calibration fixed during inversion. The static control shares measured frequencies over time and estimates circular contours from the resulting magnitude. The standalone control supplies a dense zero-fill predictor outside the required interface. It and the untouched starter both reach the unimplemented encoder, which the worker records as a failed case.

| Regime | Axes over cap for archived winner | Axes over cap for sequential control |
|---|---|---|
"""
for group in dev["regime_metrics"]:
    bars = " | ".join(", ".join(failures(controls[k])[group]) or "none" for k in ("r0_winner","strong_competent_baseline"))
    report += f"| {group} | {bars} |\n"
report += f"""
## Determinism and execution

Both repeats match every recorded batch, regime and pooled metric for their respective seeds. The delayed first-input replay has zero maximum difference on all three outputs. The slowest full worker took {max(times):.3f} s against the 550 s cutoff, giving {550/max(times):.2f}× headroom. The external verifier timeout is 600 s.

| Run | Reward | Seconds | Peak reserved MiB | Peak RSS MiB | Combined MiB |
|---|---:|---:|---:|---:|---:|
"""
for name,x in oracle.items():
    v=x["resources"]
    report+=f"| {name} | 1.0 | {v['elapsed_sec']} | {v['peak_gpu_mib']} | {v['peak_rss_mib']} | {v['peak_total_mib']} |\n"
report+="""
The harness uses the requested ARM64 image tag with one GPU on this host, two CPUs, all four thread settings at two, a 4 GiB cgroup, no network and disposable named containers. Runs use the real test.sh entry point. Logs, worker reports, the seed and SHA-256 manifest are under runs/r1. The two threads per library were set explicitly on each manual Docker run. The private arithmetic checks cover valid and invalid topology, phase wrapping and zero signal, cyclic differences, Dice, missing-frequency error, paired retrieval, token ordering and the acquisition mask across all profiles. The public smoke checks schema only. Run gate to rebuild and repeat the controls and oracle pairs. These are Role A manual Docker runs. Independent Harbor verification belongs to Role B. Existing B and C reports describe Round 0.
"""
(a/"A-REPORT.md").write_text(report)
status=json.loads((a/"r0-backup/A-STATUS.json").read_text())
status.update(status="ready_for_b",round=1,wrong_controls_failed=5,control_rewards={k:0.0 for k in controls},
              strong_baseline_failed_regimes=counts["strong_competent_baseline"],winner_failed_regimes=counts["r0_winner"],
              regimes=6,profiles=12,oracle_rewards={k:1.0 for k in oracle},
              min_headroom_pct=round(min(margins),3),max_headroom_pct=round(max(margins),3),
              min_runtime_factor=round(550/max(times),3),evidence="runs/r1",
              real_system_mechanisms=["complex masked cine patch encoding", "segmented alternating readout with latent drift and gating errors",
              "blood and muscle compartment inference", "paired structural motion and slab dynamics", "topology and complex signal recovery"])
(a/"A-STATUS.json").write_text(json.dumps(status,indent=2)+"\n")
