"""Rebuild private evidence after running repair/final.sh for oracle and controls."""

from pathlib import Path
import json
import hashlib

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
r = a / "repair"
root = r / "final"


def read(path):
    return json.loads(path.read_text())


seed = read(a / "seed_spec.json")
offset = int((r / "offset").read_text())
controls = [
    "nop",
    "standalone_bypass",
    "decoupled_or_static",
    "strong_competent_baseline",
]
runs = ["new1", "new2", "dev1", "dev2", "stress1", "stress2", "extra1", "extra2"]
additional = [f"hold{i}_" for i in range(1, 5)]
runs += [key + str(rep) for key in additional for rep in (1, 2)]


def evidence(k):
    return r / "release" if k in controls or k.startswith(("new", "dev")) else root


results = {k: read(evidence(k) / (k + ".json")) for k in runs + controls}
for name, digest in read(r / "inventory.json").items():
    assert hashlib.sha256((t / name).read_bytes()).hexdigest() == digest
for name, x in results.items():
    assert x["counts"]["total"] == 56
    assert x["families"]["runtime_and_resources"]["pass"]
    assert x["families"]["integrity_and_contract"]["pass"]
    assert (x["counts"]["pass"] == 56) == (name in runs)
    reward, peak = (evidence(name) / (name + ".log")).read_text().splitlines()[-2:]
    assert float(reward) == float(name in runs)
    assert int(peak) < 3 * 1024**3
for kind in ["new", "dev", "stress", "extra", *additional]:
    x, y = results[kind + "1"], results[kind + "2"]
    for key, m in x["metrics"].items():
        for side in ["pooled", "worst"]:
            assert abs(m[side] - y["metrics"][key][side]) < 1.0e-10
    assert [c for c in x["cases"] if "metrics" in c] == [
        c for c in y["cases"] if "metrics" in c
    ]
dev = results["dev1"]["metrics"]
cal = results["stress1"]["metrics"]
hold = results["new1"]["metrics"]
new_offset = int((r / "new-offset").read_text())
extra_offset = int((r / "extra-offset").read_text())
assert dev != hold
for key in ["dev1", "dev2", "new1", "new2"]:
    old = read(root / (key + ".json"))
    assert old["counts"]["pass"] == 56
    for k, m in results[key]["metrics"].items():
        for side in ["pooled", "worst"]:
            assert abs(m[side] - old["metrics"][k][side]) < 1e-10
            margin = 100 * (1 - m[side] / m[side + "_ceiling"])
            assert 15 <= margin <= 24
for key in runs:
    if evidence(key) == root:
        for k, m in results[key]["metrics"].items():
            for side in ["pooled", "worst"]:
                bound = dev[k][side + "_ceiling"]
                assert m[side] <= m[side + "_ceiling"] <= bound
                m[side + "_headroom_pct"] = 100 * (1 - m[side] / bound)
                m[side + "_ceiling"] = bound
for agent in ["oracle", "nop"]:
    job = r / "release-harbor" / ("sql-243-repair-" + agent)
    summary = read(job / "result.json")
    assert (
        summary["stats"]["n_completed_trials"] == 1
        and not summary["stats"]["n_errored_trials"]
    )
    (reward,) = job.glob("*/verifier/reward.txt")
    assert float(reward.read_text()) == float(agent == "oracle")
    assert (
        read(reward.with_name("results.json"))["counts"]
        == results["dev1" if agent == "oracle" else "nop"]["counts"]
    )
s = results[controls[-1]]
regimes = {
    name: diag["means"]
    for name, diag in s["families"].items()
    if name.startswith("regime_")
}
failed = {
    name: [k for k in dev if vals[k] > dev[k]["worst_ceiling"]]
    for name, vals in regimes.items()
}
nfail = sum(len(v) >= 2 for v in failed.values())
assert nfail >= 4
doc = [
    f"""# Role A repair verification

The repaired solver passed the independent 36-assay suite under the original limits. Every limit was subsequently tightened. The final Docker checks and native Harbor 0.28.0 jobs used the stricter limits. Harbor rewarded oracle 1.0 and nop 0.0 with zero errors.

## Execution and repair

The immutable pipeline calls the upstream DIA-NN reader, aligns shuffled metadata, excludes contaminants and null genes, and executes the AnnData feature filter. At least 51 of 72 sites in one niche suffice. The first hook estimates response before the pipeline copies raw and response layers and subtracts response. The second hook receives only that assay and restores the biological matrix. The static control still runs the original Gaussian imputer. The reference replaces its estimator. Both full-file hashes, both protected prefixes, permissions and function identity checks passed. See PROVENANCE.md for the paper mapping.

The response estimator alternates robust window and cubic spline fits with shared biological subspaces. Rotation and robust regression separate concentrated protein modules from the technical surface. Reducing unsupported spline flexibility improves extrapolation across elution gaps. Clipping, subtracting the column mean and scaling saturated columns preserves the response gauge. Whitening has a norm floor of 1e-8 and weighted normal equations have a small diagonal floor.

Masked group medians fall back to the paired niche, then the protein and finally 20. The spatial iteration tapers distances within each section and limits isolated leverage. The final robust Gauss–Newton fit combines positive per-cell abundance on the linear scale with regularized niche, slide, interaction and program effects in log space. This shares information across both slides even for markers with no local detections. Estimated residual variance shrinks each protein's within-slide deviations, retaining individual site variation without imposing tissue structure on flat markers. The result is clipped to [0,40].

The public smoke passed before and after installation. In this checkout seed 245100 had no empty retained group. Seed 245117 had three empty groups affecting two proteins. Both ran in every dev verification. The separate repair/edges.py regression also exercised a completely unmeasured niche, constant data, zero factor loadings and saturation of both outputs. See repair/edge.log.

## Evidence and limits

The generator, score computation and integrity logic are unchanged. Only CEILINGS changed in grade.py. The contract also clarifies missing groups, distance ties and repeat tolerance. The first revision passed the original checks on dev and calibration offsets 279651 and 820153 (repair/v10_*.json). Its first stress check at offset 1548112 passed but spatial headroom reached 31.18% on the worst regime. Results from that check are retained in repair/preliminary. This motivated explicitly pooling the residual variance across proteins when the clean observation count is small, and tighter ceiling calibration. The earlier stress set became calibration data. A second check at offset 64014243 passed, but three worst margins ranged from 24.50% to 26.63%. Only the response, contrast and spatial worst ceilings were tightened again. The solver stayed fixed during that threshold revision. These results are in repair/second. None of these draws is presented as the final holdout.

At offset {offset}, the previous model passed. One worst margin was 24.11%. The contrast worst ceiling was subsequently tightened from 0.0660 to 0.0655. This ceiling change did not affect predictions. For clarity, this stress suite is included in the calibration history. Its earlier results are in repair/third.

A check at 1210355471 exposed 11.13% spatial worst headroom in heavy interference (repair/fourth). Increasing the estimated projection-noise penalty and retaining a smaller fraction of site residuals recovered 16.27% there. No limits changed. That draw is also calibration data. The frozen reference was checked in Docker against the original grader (repair/frozen.json). Its 56 checks passed and the dev scores match to 1e-10.

Five further checks exposed residual sensitivity to censoring. At offset 2261027974, the earlier solver scored 55/56 twice. Missing RMSE in the abrupt-step regime reached 0.13643 against 0.1350. Very weak markers with only one or two detections could be dominated by positive interference. The final model estimates the background loss rate from bright proteins and fits a per-assay detection transition on the calibrated signal plus response. A Bernoulli score and Fisher information enter the same weighted fit as the observed intensities. Sparse groups borrow more across sections, with stronger regularization on weak proteins and reduced dependence on isolated high readings. The reference also balances the projection-noise estimate with site residual retention. The missing-value ceiling stayed fixed throughout this repair. All five sets were rerun and are labeled as regression tests below.

The final prospective holdout at offset {new_offset} was drawn after the last model change. See repair/final.sha256 for the pre-release freeze, repair/final/new1.json and new2.json for the initial results, and repair/release for the published configuration. Seeds equal 243100 + 1000 times the regime index + 17 times the replicate index + offset. Each suite has 12 regimes and three assays per regime. Only the temporary grader call in the stress container passes this offset. All suites share the same physical profiles. No agent trial was conducted with a frontier model.

The initial holdout passed twice with margins of 18.53–23.64%. On dev the worst spatial RMSE was 0.11373588, giving 13.84% against the intermediate 0.1320 limit. Based on dev alone, the published worst spatial ceiling is the smallest multiple of 0.001 allowing 15% headroom, namely 0.1340. This adjustment followed the holdout run. It remains tighter than the original 0.2000. Neither predictions nor seeds changed. Dev and the holdout were each run twice again, the four controls were rerun and Harbor was rerun. All six auxiliary suites had already passed twice at the stricter intermediate limit. Their headroom below is recomputed against the published limit from the archived unrounded RMSEs.

Headroom is 100 times one minus RMSE divided by its ceiling. Each pair below is pooled / maximum regime mean. Grading uses unrounded values. The table rounds for display.

| Metric | Original ceilings | Final ceilings | Dev RMSE | Dev margin % | Stress RMSE | Stress margin % | Holdout RMSE | Holdout margin % |
|---|---|---|---|---|---|---|---|---|"""
]


def pair(m, suffix="", fmt=".6f"):
    return " / ".join(format(m[side + suffix], fmt) for side in ("pooled", "worst"))


frozen = read(r / "frozen.json")
assert frozen["counts"]["pass"] == 56
original = frozen["metrics"]
for key, m in dev.items():
    for side in ["pooled", "worst"]:
        assert abs(m[side] - original[key][side]) < 1e-10
for k, m in dev.items():
    doc.append(
        "| "
        + " | ".join(
            [
                k.title(),
                pair(original[k], "_ceiling", ".4f"),
                pair(m, "_ceiling", ".4f"),
                pair(m),
                pair(m, "_headroom_pct", ".2f"),
                pair(cal[k]),
                pair(cal[k], "_headroom_pct", ".2f"),
                pair(hold[k]),
                pair(hold[k], "_headroom_pct", ".2f"),
            ]
        )
        + " |"
    )
draws = [results["extra1"]["metrics"]] + [
    results[k + "1"]["metrics"] for k in additional
]
doc.append("""
## Regression suites used during repair

The earlier solver passed the first suite with 31.69% headroom on the worst spatial score. Four additional offsets were specified in repair/fifth/plan.md to check variability. The prior outputs, including the failure, remain in repair/fifth/final. This table reports the final solver on those same five suites. No draw was excluded. Each suite was run twice and graded independently using all 12 ceilings. Each reward is based solely on that suite. The averages below summarize repeated measurements and do not determine the reward.

| Offset | Response % | Missing % | Interference % | Clean % | Contrast % | Spatial % |
|---|---|---|---|---|---|---|""")
for i, d in enumerate(draws):
    doc.append(
        f"| {extra_offset + i * 1000003} | "
        + " | ".join(pair(d[k], "_headroom_pct", ".2f") for k in dev)
        + " |"
    )


def margins(k, side):
    return [100 * (1 - d[k][side] / d[k][side + "_ceiling"]) for d in draws]


from statistics import mean

doc.append(
    "| Mean | "
    + " | ".join(
        " / ".join(f"{mean(margins(k, side)):.2f}" for side in ("pooled", "worst"))
        for k in dev
    )
    + " |"
)
all_margins = [v for k in dev for side in ("pooled", "worst") for v in margins(k, side)]
in_range = sum(15 <= v <= 24 for v in all_margins)
doc.append(f"""
Across the five regression suites, {in_range} of 60 unrounded margins were within 15–24%. The minimum was {min(all_margins):.2f}% and the maximum was {max(all_margins):.2f}%. The requested interval does not hold for every seed. The complete results remain available to Role B.""")
doc.append("""
## Docker execution

The offline ARM64 runs used the authorized image, root installer, isolated nobody worker, two CPUs, thread caps of two, no GPU and a 3 GiB cgroup with swap disabled. All 36 assay rows agree at verifier reporting precision across repeats. All aggregate score differences are below 1e-10. Each worker also repeated its first assay after all others.

| Run | Reward | Checks | Total s | Worker s | Worker GiB | Cgroup peak GiB | Repeat error |
|---|---:|---:|---:|---:|---:|---:|---|""")
for name, x in results.items():
    d = x["families"]["runtime_and_resources"]
    repeat = next(
        c["detail"] for c in x["cases"] if c["name"] == "determinism_and_independence"
    )
    reward, peak = (evidence(name) / (name + ".log")).read_text().splitlines()[-2:]
    doc.append(
        f"| {name} | {reward} | {x['counts']['pass']}/56 | {x['verifier_total_sec']} | {d['worker_sec']} | {d['peak_rss_gib']} | {int(peak) / 1024**3:.3f} | {repeat} |"
    )
slow = max(results[k]["verifier_total_sec"] for k in runs)
assert slow < 120
doc.append(f"""
The slowest manual reference run used {slow:.3f} s of 600 s ({600 / slow:.1f}× allowance). Each pass includes five integrity and permissions checks, two resource checks, 36 assay checks, one repeat check and 12 quantitative limits. Output bounds are mandatory on every assay.

## Control discrimination

The starter uses zero response and seeded Gaussian recovery. The standalone pandas bypass runs its own reader and group medians on the smoke input, leaving the required path untouched. It therefore receives the starter score. The static variant estimates one offset per run and uses upstream imputation. The strong solver combines Huber regression over windows and elution basis functions, repeated recentering, paired fallback, composition and group regression, smoothed rank-11 spectral shrinkage, variance shrinkage and residual blending. All four completed normally and failed on numerical quality. The strong solver exceeded at least two worst ceilings in {nfail} of 12 regimes.

| Control | Response | Missing | Interference | Clean | Contrast | Spatial |
|---|---|---|---|---|---|---|""")
for name in controls:
    doc.append(
        "| "
        + name
        + " | "
        + " | ".join(pair(m) for m in results[name]["metrics"].values())
        + " |"
    )
doc.append("""
| Strong baseline regime | Response | Missing | Interference | Clean | Contrast | Spatial | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name, row in regimes.items():
    doc.append(
        "| "
        + name
        + " | "
        + " | ".join(f"{row[k]:.6f}" for k in dev)
        + f" | {len(failed[name])} |"
    )
doc.append(f"""
## Reproduction

From the task directory, build environment with the tag bmebench-a-{a.name}:dev. From this private directory run bash repair/release.sh dev new nop standalone_bypass decoupled_or_static strong_competent_baseline and bash repair/release-harbor.sh. The raw release reports and native jobs are in repair/release and repair/release-harbor. Auxiliary evidence and pre-release history are in repair/final. Use run.sh oracle with a numeric seed offset to reproduce individual suites. The private inventory records task hashes. The original review and its historical status are preserved separately. The old calibration and results directories predate the independent grader.
""")
(a / "A-REPORT.md").write_text("\n".join(doc))
status = dict(
    status="ready_for_b",
    task_id=a.name,
    subdomain=seed["subdomain"],
    stack=seed["stack"],
    gpu_required=False,
    repo_url=seed["repo_url"],
    commit_sha=seed["head_sha"],
    real_system_mechanisms=[
        "DIA-NN protein-group import and AnnData metadata alignment",
        "Any-niche coverage QC across paired sections",
        "Robust window and elution response estimation",
        "Linear cell-mixture recovery with spatial variance shrinkage",
        "Paired niche contrasts and within-section spatial autocorrelation",
    ],
    wrong_controls_failed=4,
    strong_baseline_failed_regimes=nfail,
)
(a / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
