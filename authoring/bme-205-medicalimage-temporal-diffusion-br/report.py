"""Render the handoff only after checking current Docker and Harbor evidence."""
import ast
import json
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
logs = root / "recheck"
spec = json.loads((root / "seed_spec.json").read_text())
task = root.parents[1] / "tasks" / spec["task_id"]
for line in ((logs / "snapshot.sha256").read_text() + (logs / "frozen.sha256").read_text()).splitlines():
    digest, file = line.split()
    assert digest == hashlib.sha256((task / file).read_bytes()).hexdigest(), file

def read(name):
    return json.loads((logs / (name + ".json")).read_text())

def records(data):
    return [r for r in data["cases"] if r.get("metrics")]

def table(rows):
    for name, values in rows.items():
        add(f"| {name} | " + " | ".join(f"{values[k]:.7f}" for k in axes)
            + f" | {sum(values[k] > limits[k]['worst'] for k in axes)} |")

controls = ["nop", "standalone_bypass", "decoupled_or_static", "strong_competent_baseline"]
suites = ["dev", "stress"]
names = [suite + n for suite in suites for n in ("1", "2")]
data = {name: read(name) for name in names + controls}
dev = data["dev1"]["summary"]
limits = dev["sla"]
axes = list(limits)
doc = (task / "environment/CONTRACT.md").read_text().splitlines()
for i, k in enumerate(axes):
    row = doc[doc.index("|---|---|---:|---:|") + i + 1]
    assert list(map(float, row.split("|")[-3:-1])) == [limits[k][m + "_ceiling"] for m in ("pooled", "worst")]
for suite in suites:
    a, b = [data[suite+n] for n in ("1", "2")]
    assert a["counts"]["pass"] == b["counts"]["pass"] == 82
    assert len(records(a)) == 60 and records(a) == records(b)
    assert a["summary"]["sla"] == b["summary"]["sla"]
    for k in axes:
        for m in ("pooled", "worst"):
            result = a["summary"]["sla"][k]
            assert 15 <= result[m + "_headroom_pct"] <= 28, (suite, k, m, result)
            assert result[m + "_ceiling"] == limits[k][m + "_ceiling"]
for a, b in [("dev1", "coupled"), ("stress1", "fresh")]:
    assert records(data[a]) == records(read(b))
    assert all(18 <= item["pooled_headroom_pct"] <= 24 for item in data[a]["summary"]["sla"].values())
for name in names:
    assert data[name]["summary"]["elapsed_sec"] <= 120
for name in controls:
    assert data[name]["counts"]["fail"] > 0
    assert "reward=0.0" in (logs / (name + ".log")).read_text()
strong = data[controls[-1]]
assert strong["counts"]["pass"] == 72 and strong["families"]["F_quantitative_slas"]["fail"] == 10
failed = sum(sum(row[k] > limits[k]["worst"] for k in axes) >= 2
             for row in strong["summary"]["per_regime_means"].values())
assert failed >= 4
assert data["standalone_bypass"]["families"]["F_api_antibypass"]["fail"] > 0
assert "oracle reward 1.0 passed 82" in (logs / "harbor.log").read_text()
lines = []
add = lines.append
add("""# Role A repair and validation

The oracle now clears the independent verifier on all 60 original studies. The 12 regimes, five studies per regime, reference operators, metric definitions, original seeds and dual aggregation are intact. The only verifier change is a stricter set of ten ceilings, mirrored in the public contract. All other public files retain the prior handoff hashes.

## Reconstruction and repair

The protected wrapper passes the current fit callable into the sequence solver. The solver builds a path matrix in branch slowness coordinates, estimates separate backward anatomy and forward vessel motion, then fits dispersed node kinetics and device shadows together. It projects derivatives through the calibrated sparse detector and eliminates frame offsets in the joint normal equations. Candidate last-arriving leaves handle changes in the shared normalization. The protected renderer calls the upstream node traversal, gamma samples and residual calculation on each submission. Independent rendering from the reported state supplies all five errors. No external training, clinical data, checkpoint or GPU is involved. See PROVENANCE.md for the precise boundaries of the adaptation.

* Early fast injection. A single late template mistook residual device tracks for persistent washout. The solver now computes clipped image correlations for each node and integer translation, compares 56 timing hypotheses spanning the allowed interval and profiles out a common gain. It weights the initial respiratory and cardiac fit by measured improvement over an empty exposure. An unsupported template cannot steer the phase fit merely by having a large gradient.
* Faint onset. The global subpixel reset and local motion override now charge increasing cost for a distant shift. An override must improve the robust objective over both the harmonic prediction and a blank vessel layer. Real abrupt motion can still win when the evidence supports it. Cubic centerlines, local normal widths and shadow-dependent uncertainty reduce interference at crossings. The solver preserves rapid low-order scatter changes and refits anatomy after updating the devices. It alternates the shadow and kinetic fits until the concentration change is small or five outer passes have completed.
* Overlapping tips. Among leaves that could plausibly arrive last, the solver measures detector overlap using only edges unique to each terminal. For competitive overlapping leaves it shifts the last arrival, refits motion and flow and compares the resulting image losses under a log-speed prior. This resolves local minima at changes in the maximum travel time.
* No case ID, seed, regime, fixed acquisition index or ground truth enters the reconstruction. The private regression checks use truth only after inference.

### Reproduced counterexamples

| Study | Version | Anatomy | Density | Temporal | Distal | Dice loss |
|---|---|---:|---:|---:|---:|---:|""")
before = [ast.literal_eval(x) for x in (logs / "before.log").read_text().splitlines() if x.startswith("{")]
for old, code in zip(before, ["R06", "R10"]):
    new = next(row["metrics"] for row in records(data["dev1"]) if row["id"].startswith(code) and row["id"].endswith("_s1"))
    for label, scores in [("Original", old), ("Repaired", new)]:
        add(f"| {code} s1 | {label} | " + " | ".join(f"{scores[k]:.7f}" for k in axes) + " |")
add("""
Single-study values are diagnostics. The contract caps pooled and worst regime means. Individual distal errors can be higher where device shadows obscure thin daughters.

## Validation design

The development set uses the unchanged Role B generator with seed 205000 + 100r + s for zero-based r and s. A separate pilot offset of 1000000 supported development. The first validation round at offset 2000000 exposed excess worst-regime slack. A second offset of 3000000 revealed an ambiguity between distal branches. At offset 4000000 a device crossing the inlet degraded density. The final stress run uses offset 5000000 for every study with identical generation and evaluation logic. This set was unseen by the solver during development. The solver's per-study scores in coupled.json and fresh.json were used to calibrate the final numerical ceilings. The stress set therefore checks solver generalization and is part of threshold calibration. No seed or study was dropped. Both final suites ran twice from clean containers. All 60 per-study metric dictionaries and all aggregate scores match exactly within each pair. The verifier also checks immediate and interleaved repeats at 1e-9. Logs, raw results and task hashes are in recheck/.

The ARM64 image runs offline with two CPUs, all four thread variables set to two, a 3 GiB memory and swap limit, and zero VRAM. Peak below is the whole cgroup peak. The timeout factor is 600 seconds divided by verifier time. The discrete gates require every applicable check to pass. The starter throws before the direct graded call, so its verifier records one fewer check.

| Run | Checks passed | Reward | Seconds | Timeout factor | RSS GiB | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|""")
for name, d in data.items():
    s, c = d["summary"], d["counts"]
    sec = s["elapsed_sec"]
    peak = int((logs / (name + ".log")).read_text().strip().splitlines()[-1]) / 2**30
    assert peak <= 3
    add(f"| {name} | {c['pass']}/{c['total']} | {float(c['fail']==0):.1f} | {sec:.2f} | {600/sec:.1f}× | {s['peak_rss_gib']:.3f} | {peak:.3f} |")
add("""
## Continuous scores

Headroom is 100 × (ceiling − error) / ceiling. The verifier compares unrounded float64 errors. Worst is the maximum of 12 separate means for the indicated metric.

| Axis | Lock | Ceiling | Development | Margin | Stress | Margin | Strong control |
|---|---|---:|---:|---:|---:|---:|---:|""")
for k in axes:
    for m in ("pooled", "worst"):
        row = f"| {k} | {m} | {limits[k][m+'_ceiling']} |"
        for suite in suites:
            result = data[suite+"1"]["summary"]["sla"][k]
            row += f" {result[m]:.8f} | {result[m+'_headroom_pct']:.2f}% |"
        add(row + f" {strong['summary']['sla'][k][m]:.8f} |")
add("""
All five pooled axes on both suites are within 18–24%. All ten gates on each suite are within the 15–28% outer band. The worst temporal scores have a larger spread than the pooled scores. A common ceiling inside the narrower interval is impossible for these two worst temporal means, since 0.0418995 / 0.82 exceeds 0.0356556 / 0.76. No individual regime can offset another regime exceeding a ceiling.

## Calibration history

The first repair already passed both runs on both suites. At offset 2000000, temporal and mask worst-case headroom exceeded 28%. The subsequent calibration used the same studies to assess a motion prior that depends on displacement, a narrower slowness prior and tighter convergence. Results from that offset are development evidence. The final stress run uses different seeds.

| Axis | First dev mean | First dev worst | First stress mean | First stress worst | First stress worst margin |
|---|---:|---:|---:|---:|---:|""")
for k in axes:
    a = read("initial/dev1")["summary"]["sla"][k]
    b = read("initial/stress1")["summary"]["sla"][k]
    add(f"| {k} | {a['pooled']:.8f} | {a['worst']:.8f} | {b['pooled']:.8f} | {b['worst']:.8f} | {b['worst_headroom_pct']:.2f}% |")
add("""
At offset 3000000, the original worst distal margin was 7.2%. The R02 study at index 2 had two heavily overlapping leaf projections. The table below compares the full suite before and after the alternate-arrival refit. The full observations are in recheck/second/stress1.json and recheck/overlap.json.

| Axis | Earlier mean | Earlier worst | Repaired mean | Repaired worst |
|---|---:|---:|---:|---:|""")
prior, repaired = read("second/stress1"), read("overlap")
assert repaired["counts"]["pass"] == 82
for k in axes:
    a, b = [res["summary"]["sla"][k] for res in (prior, repaired)]
    add(f"| {k} | {a['pooled']:.8f} | {a['worst']:.8f} | {b['pooled']:.8f} | {b['worst']:.8f} |")
old, new = [records(d)[7]["metrics"]["distal_enhancement"] for d in (prior, repaired)]
assert new < old
add(f"\nThe affected study's distal error fell from {old:.6f} to {new:.6f}.")
add("""
At offset 4000000 the previous worst density and Dice loss margins were 7.8% and 14.0%. Repeating the shadow fit during kinetic refinement yielded these changes on that set. The archived results are recheck/third/stress1.json and recheck/coupled4.json.

| Axis | Earlier mean | Earlier worst | Repaired mean | Repaired worst |
|---|---:|---:|---:|---:|""")
prior, repaired = read("third/stress1"), read("coupled4")
assert repaired["counts"]["pass"] == 82
for k in axes:
    a, b = [res["summary"]["sla"][k] for res in (prior, repaired)]
    add(f"| {k} | {a['pooled']:.8f} | {a['worst']:.8f} | {b['pooled']:.8f} | {b['worst']:.8f} |")
add("""
For comparison, the frozen solver on offset 4000000 also clears every final ceiling. The margins below are recomputed directly from the recorded errors without changing their values.

| Axis | Pooled margin | Worst margin |
|---|---:|---:|""")
for k in axes:
    margins = [100 * (1 - repaired["summary"]["sla"][k][m]/limits[k][m+"_ceiling"]) for m in ("pooled", "worst")]
    assert min(margins) >= 15 and max(margins) <= 28
    add(f"| {k} | {margins[0]:.2f}% | {margins[1]:.2f}% |")
add("""
## Discrete checks

| Family | Development | Stress | Required |
|---|---:|---:|---:|""")
for family, c in data["dev1"]["families"].items():
    add(f"| {family} | {c['pass']} | {data['stress1']['families'][family]['pass']} | {c['total']} |")
add(f"""
## Control discrimination

The untouched starter has no estimate. The bypass uses a separate transport implementation and ignores the supplied callback. The static variant registers anatomy but keeps nominal kinetics and zero vessel displacement. The strong control performs robust multiscale ten-parameter registration, alternating vessel projection, full motion-box matching, harmonic smoothing and joint analytic transport and subpixel updates with a branch prior. It passes every structural check. Its two passes lack explicit device separation and the subsequent joint refits. It fails both locks on all five axes and exceeds at least two regime ceilings in {failed} of 12 regimes.

| Control | Failed families and counts |
|---|---|""")
for name in controls:
    families = data[name]["families"]
    message = ", ".join(f"{family} ({c['fail']})" for family, c in families.items() if c["fail"] and family.startswith("F_"))
    add(f"| {name} | {message}, failed study checks ({sum(c['fail'] for f,c in families.items() if f.startswith('R'))}) |")
for name in ("dev1","stress1",controls[-1]):
    add(f"""
### {name} regime means

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Axes above ceiling |
|---|---:|---:|---:|---:|---:|---:|""")
    table(data[name]["summary"]["per_regime_means"])
add("""
## Additional checks and reproduction

Run ./gates in the private authoring directory, then ./harbor_gate with a fresh native job directory, then python3 report.py. The physics check compares the independent truth with the protected renderer and vectorized kinetics at the same state. The profile check spans 24 orientations, four widths and three straight or curved support patterns. The regression windows are frames 2–3 and 15–23 inclusive. Six additional paired checks translate the vessel layer by (1.4, −1.3) pixels for two frames starting at peak energy. These preserve the original nuisance and noise realization, so they test motion sensitivity separately from the scored acquisitions. Native Harbor 0.28.0 runs the main-container tests with no verifier override.

```text""")
for name in ("regcheck","motion","physics","profiles","harbor"):
    add((logs / (name+".log")).read_text().strip())
add("```")
(root / "A-REPORT.md").write_text("\n".join(lines)+"\n")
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
