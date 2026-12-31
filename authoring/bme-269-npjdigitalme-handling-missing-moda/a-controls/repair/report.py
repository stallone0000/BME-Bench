import json, hashlib, sys
from pathlib import Path

root = Path(__file__).resolve().parent
a = root.parents[1]
t = a.parents[1] / "tasks" / a.name


def read(p):
    return json.loads(p.read_text())


seed = read(a / "seed_spec.json")
caps = read(root / "caps.json")
manifest = read(root / "manifest.json")
for f, h in manifest["files"].items():
    assert hashlib.sha256((t / f).read_bytes()).hexdigest() == h
rows = list(caps)
axes = list(caps["Pooled"])
names = ["released1", "released2"]
controls = dict(
    nop="Untouched starter",
    bypass="Standalone QC ridge",
    decoupled="Static transfer",
    sparse="Coupled sparse baseline",
    em="Joint EM and Huber MAP",
)


def run(name):
    d = read(root / f"logs/{name}.json")
    log = (root / f"logs/{name}.log").read_text()
    reward = float(log.split("BEGIN_RESULT")[0].strip().splitlines()[-1])
    assert reward == float(d["counts"]["fail"] == 0)
    d["reward"] = reward
    return d


def margin(metrics):
    return {r: {m: 100 * (1 - metrics[r][m] / caps[r][m]) for m in axes} for r in rows}


def vector(v):
    return " | ".join(f"{v[k]:.6f}" for k in axes)


def pct(v):
    return " | ".join(f"{v[k]:.2f}%" for k in axes)


def grid(h):
    return "| " + h + " | " + " | ".join(axes) + " |\n|---|" + "---:|" * 5 + "\n"


if "--show" in sys.argv:
    for f in ["dev1", "fresh1", "em", "sparse"]:
        if not (root / f"logs/{f}.json").exists():
            continue
        d = run(f)
        print(f, d["counts"], d["resources"])
        for r, v in margin(d["metrics"]).items():
            print(r, pct(v))
    exit()
d = {k: run(k) for k in names + list(controls) + ["finalfrozen", "finallegacy"]}
assert all(d[k]["reward"] == 1.0 for k in names + ["finalfrozen", "finallegacy"])
assert all(d[k]["reward"] == 0 for k in controls)
assert all(d[k]["counts"]["pass"] == 38 for k in names)
assert d["released1"]["metrics"] == d["released2"]["metrics"]
from summarize import summarize

mean, seeds = summarize(run, names, d, caps, manifest)
ms = {"released1": margin(d["released1"]["metrics"]), "mean": margin(mean)}
binding = {k: {m: min(v[r][m] for r in rows) for m in axes} for k, v in ms.items()}
failures = {
    c: {r: [m for m in axes if d[c]["metrics"][r][m] > caps[r][m]] for r in rows}
    for c in controls
    if c != "nop"
}
assert all(len(failures[c][r]) >= 2 for c in ["em", "sparse"] for r in rows[1:])
wall = max(d[k]["resources"]["wall_sec"] for k in names)
rss = max(d[k]["resources"]["total_peak_rss_mib"] for k in names)
assert wall <= 120 and rss <= 3072
every = [x for v in ms.values() for row in v.values() for x in row.values()]
bound = [x for v in binding.values() for x in v.values()]
assert min(bound) >= 15 and max(bound) <= 24
assert min(every) >= 15 and max(every) <= 28
assert all(15 <= x <= 24 for v in ms.values() for x in v["Pooled"].values())
assert all(
    d[c]["families"]["integrity_and_interface"]["passed"]
    for c in controls
    if c != "nop"
)
audit = dict(
    oracle={k: d[k] for k in names},
    headroom=ms,
    binding=binding,
    controls=failures,
    sha=manifest["files"],
    release_seed_bases=seeds,
    reference_regressions={k: d[k] for k in ("finalfrozen", "finallegacy")},
    control_results={k: d[k] for k in controls},
)
(root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
text = f"""# Role A repair verification

The repaired oracle restores the paired measurements and calibrates the frozen survival service in a single CPU worker. All figures come from the two-core, network-disabled ARM64 image built from the authorized base. The grader runs outside the candidate worker in that same container. There is no GPU request.

## Original counterexample

The frozen Role B verifier in `a-controls/repair/original` still uses all of the original limits, center seeds, transformations, scoring and 37 checks. The previous oracle had failed 18 of the 25 limits. The frozen verifier emits a PyTorch warning when viewing read-only arrays. The released verifier passes writable copies for scoring and retains read-only candidate inputs. The repaired run passed {d['finalfrozen']['counts']['pass']}/37 with reward 1.0 in {d['finalfrozen']['resources']['wall_sec']:.3f} s. The earlier independent generator in `a-controls/validation` has a different number of biological factors, much more frequent focal changes and a different signal-to-noise ratio. It also passed {d['finallegacy']['counts']['pass']}/38 in {d['finallegacy']['resources']['elapsed_sec']:.3f} s.

""" + grid("Original suite")
for r in rows:
    text += f"| {r} | {vector(d['finalfrozen']['metrics'][r])} |\n"
text += """
## Mechanism and repair

* The benchmark begins after descriptor extraction. In the grader, the pinned learner gathers present branches, embeds scalar features with missing-value padding, masks keys and queries, restores absent rows as zero latents and fuses the three streams through the fixed interaction head. It scores both sides of the audit and reruns the learner for each withdrawal. The oracle retains the upstream torch loss class, inclusive risk sets and death normalization. The slope comes from the convex partial-likelihood derivative with a flat-score tie at 0.25. Cumulative hazards count each tied death with the full monthly denominator. The private source map is in PROVENANCE.md.
* Six candidate partitions from normalized additive and slope-interaction residuals compete on robust regression cost. Joint refits update routes throughout. Two shared technical directions are solved by iteratively weighted least squares. Batch regressions carry their scale and location changes into the offsets, mixing matrices and shared loadings.
* Robust factor analysis separates the dominant clean covariance and coordinate-specific variance. Panel residuals estimate channel noise after technical correction. The masked covariance propagates both sources of uncertainty into the posterior. Preliminary patient fits supply batch medians, historical and evaluation covariance matrices and smoothed batch version probabilities.
* Sparse hypotheses compare local coordinate shifts with central changes propagated through the fitted mixing columns. A variance-scaled screen precedes conditional precision updates. The model includes focal changes on missing coordinates as latent causes without filling those coordinates in the output. There is no upper amplitude cutoff. Screening, a finite active set and approximate posterior decisions remain statistical approximations.
* Each of four families now covers three acquisition settings across eight independent centers. Two centers retain the original process, three emphasize reading noise and shifting focal prevalence, and three emphasize less distinctive mixing with shared drift and burst faults. All five errors bind both within each family and across the pooled service. The verifier checks the backbone digest again after worker exit, counts scientific imports in its time budget and avoids repeating the historical forward pass.

## Final Docker checks

The 38 checks comprise six interface and integrity checks, two calibration and survival validity checks, two repeatability checks, 25 error ceilings and three shutdown, time and memory checks. Results below use unrounded errors for all comparisons. Each consecutive pair had identical error vectors. The grader additionally repeated the first center after processing all 32. The private log directory contains the exact differences and complete check records. Five extra tied-month checks exercise constant scores, both slope endpoints and an interior optimum. Brute-force hazards and loss agree within 1e-12 on those checks.

| Run | Reward | Checks | Wall s | Shutdown s | Summed peak MiB | 600 s / wall |
|---|---:|---:|---:|---:|---:|---:|
"""
for k in names + list(controls):
    x = d[k]
    res = x["resources"]
    counts = x["counts"]
    text += f"| {controls.get(k,k)} | {x['reward']} | {counts['pass']}/{counts['total']} | {res['wall_sec']:.3f} | {res['worker_shutdown_sec']:.3f} | {res['total_peak_rss_mib']:.2f} | {600/res['wall_sec']:.2f}× |\n"
text += (
    "\n## Error ceilings, results and margins\n\nHeadroom is 100 × (1 − error / ceiling). Binding reports the smallest margin for each metric across the five rows.\n\n"
    + grid("Ceiling")
)
for r in rows:
    text += f"| {r} | {vector(caps[r])} |\n"
for k, label in [("released1", "Development"), ("mean", "Unseen, 96 centers")]:
    text += "\n" + grid(label + " errors")
    for r in rows:
        text += f"| {r} | {vector((mean if k=='mean' else d[k]['metrics'])[r])} |\n"
    text += "\n" + grid(label + " headroom")
    for r in rows:
        text += f"| {r} | {pct(ms[k][r])} |\n"
    text += f"| Binding | {pct(binding[k])} |\n"
text += f"""
Across the 96 unseen centers, pooled margins span {min(ms['mean']['Pooled'].values()):.2f}–{max(ms['mean']['Pooled'].values()):.2f}%. The five binding margins span {min(binding['mean'].values()):.2f}–{max(binding['mean'].values()):.2f}%. The closest result is Contamination Focal at {ms['mean']['Contamination']['Focal']:.2f}%. The other Contamination endpoints include two nonbinding margins above 24%. Development and unseen results all use the same published thresholds.
"""
text += """
## Discrimination

The untouched starter fails at restoration. The standalone control is a multi-output ridge map on the panel. The static control estimates a fixed set of factors and robustly projects observations. The coupled sparse baseline jointly estimates two versions, technical variation and per-batch shifts with accelerated sparse coding. The additional EM control is the exact competent baseline from the blind review, with two shared factors, channel variances, robust MAP reconstruction and full Cox calibration. All numerical controls complete the interface checks. Failure counts below are out of five continuous limits per row.

| Control | Pooled | Referral | Normalization | Contamination | Attrition |
|---|---:|---:|---:|---:|---:|
"""
for c, f in failures.items():
    text += (
        "| " + controls[c] + " | " + " | ".join(str(len(f[r])) for r in rows) + " |\n"
    )
for c in ["em", "sparse"]:
    text += "\n" + grid(controls[c])
    for r in rows:
        text += f"| {r} | {vector(d[c]['metrics'][r])} |\n"
text += """
## Holdout accounting

The three registered holdouts each contain 32 independent centers with their own patient cohorts, panels, operating parameters and outcomes. The solution, contract and grader were hashed before new bases were generated. Only center seed bases differ. Each holdout ran twice. All three contribute equally to the 96-center estimates above. Each 32-center trial separately had to earn 1.0. The development set, calibration panels and earlier pilot results are excluded from these estimates.

The initial repair already passed the original counterexample. Its original holdout passed twice, but the Attrition focal margin was only 5.21%. Those seeds then became diagnostic data. A large fixed reduction in the focal penalty improved retention at the cost of a 7.3% Attrition repair margin. The final model estimates fault odds only on the preferred pilot routes and partially pools the log odds of rare focal changes with fault odds. This accounts for the separately scored classes. Four focal limits were tightened again before the next evaluation. Equal weighting of the two log odds passed all checks but left only 14.93% on development Normalization repair. That version and its three diagnostic panels are archived separately. The final version uses two parts focal log odds to one part fault log odds for the rare class. With the solver frozen, three new panels cleared all checks, but the average Attrition survival and withdrawal margins were 12.06% and 11.07%. These diagnostic panels became calibration data. The released caps use the development vector and all six diagnostic vectors, with one vote per 32-center panel. For each cell, the mean plus 0.2 sample standard deviations was divided by 0.795, bounded to keep a development margin around 17.5–26.5%, rounded to five decimal places and limited to the original blind cap. The last constraint takes precedence. This tightened 19 of 25 original limits and left six unchanged. The full calculation is in calibrate.py. The solution did not change during this recalibration. Only then were the three release panels drawn. No release results entered calibration. The pilot logs are retained under fresh1, fresh2, testbal and testbaldev. The preliminary folder contains earlier development and control results. The logs with the release prefix identify the final evaluation. Original-verifier regression logs are finalfrozen and finallegacy.

""" + grid("Individual holdout margins")
for i in (1, 2, 3):
    for r, v in margin(d[f"release{i}-1"]["metrics"]).items():
        text += f"| {i} · {r} | {pct(v)} |\n"
text += """
The 15–24% target applies to binding axes evaluated across the registered unseen suite. It does not hold for every single panel. Focal in Contamination falls below 15% on panels 1 and 2. Focal in Attrition also falls below 15% on panel 2. Survival and Withdrawal in Contamination exceed 28% on panel 3. These individual checks all passed the published limits. The holdout margins are measured estimates. Rare findings and outcome draws cause individual 32-center panels to vary. These measurements cannot predict every new generator or guarantee that a future agent will fail.

## Reproduction and audit

From the task root build environment/ with the prescribed local development tag. Use the offline build command below. In the private a-controls directory, use ./run-repair oracle released1 and ./run-repair oracle released2 for the development suite and repair/release-block 1 through 3 for the three private pairs. Use ./run-repair with nop, standalone_bypass, decoupled_or_static, strong_competent_baseline and repair/em (supply em as the second argument) for the controls. The harness fixes CPU threads and memory and disables networking. Each run writes a complete console record and JSON under repair/logs. The public digest list is in PUBLIC-HANDOFF.md. The private repair/manifest.json records the task file hashes and pinned commit. The separate repair/release directory holds the frozen task hashes and the three seed-only variants. The solver writes only the workspace survival module.

~~~bash
docker build --network=none -t bmebench-a-bme-269-npjdigitalme-handling-missing-moda:dev environment/
~~~
"""
text += "\n## Registered bases and artifact identity\n\n"
for i, s in enumerate(seeds, 1):
    text += f"* Panel {i} uses " + ", ".join(f"{r} {s[r]}" for r in rows[1:]) + ".\n"
worker_hash = hashlib.sha256(
    "\n".join((t / "solution/solve.sh").read_text().splitlines()[4:-1]).encode() + b"\n"
).hexdigest()
for k in names + ["finalfrozen", "finallegacy"]:
    log = (root / f"logs/{k}.log").read_text()
    assert worker_hash in log and "Interface OK" in log
text += f"\nAll final oracle logs identify the same generated survival.py SHA-256, {worker_hash}. The backbone SHA-256 is {manifest['files']['environment/backbone.py']}. The full task tree passed the private identifier scan.\n"
status = {k: seed[k] for k in ("task_id", "stack", "subdomain", "repo_url")}
status.update(
    status="ready_for_b",
    gpu_required=False,
    commit_sha=seed["head_sha"],
    real_system_mechanisms=[
        "paired two-version measurement transfer with rank-two cross-stream technical factors",
        "separation of focal biology from extraction faults with batch and cohort adaptation",
        "frozen double-masked multimodal attention and branch withdrawal",
        "tied-risk Cox loss and survival calibration",
    ],
    wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=4,
    control_rewards={k: d[k]["reward"] for k in controls},
    oracle_rewards={k: d[k]["reward"] for k in names},
    oracle_verify_sec=wall,
    peak_summed_rss_mib=rss,
    minimum_runtime_ratio=600 / wall,
    original_blind_checks=d["finalfrozen"]["counts"],
    earlier_generator_checks=d["finallegacy"]["counts"],
    checks=38,
    held_out_centers=96,
    binding_headroom_range_percent=[min(bound), max(bound)],
    all_aggregate_headroom_range_percent=[min(every), max(every)],
    holdout_panels=len(seeds),
    repeats=2,
    binding_headroom_percent={"dev": binding["released1"], "unseen": binding["mean"]},
    pooled_headroom_percent={
        "dev": ms["released1"]["Pooled"],
        "unseen": ms["mean"]["Pooled"],
    },
    individual_panel_headroom_range_percent=[
        fn(
            x
            for i in range(1, 4)
            for row in margin(d[f"release{i}-1"]["metrics"]).values()
            for x in row.values()
        )
        for fn in (min, max)
    ],
    evidence="a-controls/repair/audit.json",
)
print(json.dumps(status, indent=2))
(root / "draft.md").write_text(text)
if "--publish" in sys.argv:
    (a / "A-REPORT.md").write_text(text)
    (a / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
