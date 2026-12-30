"""Run from the private authoring directory after Docker replays."""

from pathlib import Path
import json, hashlib

p = Path("r1")
meta = json.loads(Path("seed_spec.json").read_text())
t = Path("../../tasks") / meta["task_id"]


def read(k, expected):
    q = json.loads((p / (k + ".json")).read_text())
    assert q["counts"]["total"] == 49 and q["reward"] == expected
    assert f"reward={expected:.1f}" in (p / (k + ".log")).read_text()
    return q


def checks(q, prefix):
    return [c for c in q["cases"] if c["name"].startswith(prefix)]


def scores(row):
    return " / ".join(f"{v:.5f}" for v in row)


def peak(q, field):
    return max(c["details"][field] for c in checks(q, "cache_consistency"))


proof = json.loads((p / "winner-proof.json").read_text())
assert proof["rewards"] == [1, 1, 0]
report = """# Round 1 engineering report

## Result and scope

The recovered winner scored 1.0 on the archived verifier and 0.0 here. The wrapper and both editable APIs are unchanged. The original event solver still computes the correct uncompressed responses. The change is in how the service uses the compressed operator, including its effects on variation generated in earlier intervals.

The unchanged sparse kernel implements drift, migration, mutation and finite-sample closure. Each reuse consumes the result of the preceding pulse, including transported branch length and its four log sensitivities. The same two frames are reused at all six horizons. A transient approximation can change the input to every later event. The cache must also preserve the surviving segregating mass for every input cell in all five channels. This is an offline, deterministic population-genetics computation on synthetic histories. See PROVENANCE.md for the source correspondence and the distinction between the fixed-grid pulse model and the upstream lineage-expanding event.

## Recovered trial and controls

The original trial is recorded in r1/winner-proof.json. The recovery script extracted both here-documents and replayed the four reviewed string-edit commands from the trial. Both module digests match the original verifier, the archived replay and the hardened run. The archived replay passed 49/49 and reproduced all five original means exactly. Files are preserved under a-controls/r0_winner. The R0 winner passed all 12 one-interval peak checks when scored in isolation on the new histories.

| Module | SHA-256 |
|---|---|
"""
for module in ["migration", "lift"]:
    key = module + "_sha256"
    assert (
        hashlib.sha256(
            Path("a-controls/r0_winner", module + ".py").read_bytes()
        ).hexdigest()
        == proof[key]
    )
    report += f"| {module}.py | {proof[key]} |\n"
report += """
The two-cycle baseline uses the same ODE accuracy, conservation constraints, analytic gradients through weighted projections, affine recurrence and peak optimization budget as the oracle. It optimizes both of the first two occurrences including their intervening pulse, background contrast and accumulated mutation. The static fit optimizes one occurrence. Both pass all 12 cache consistency and all 12 dynamics checks. The standalone control reconstructs the canonical sparse factors internally from the grid and runs the full six-cycle optimizer. It fails both perturbed-factor calls. The nop run leaves the image untouched.

| Control | Passed | Reward | Failed replay histories | Failed regimes | Pooled scores in contract order |
|---|---:|---:|---:|---:|---|
"""
keys = [
    "r0_winner",
    "strong_competent_baseline",
    "decoupled_or_static",
    "standalone_bypass",
    "nop",
]
controls = {}
for k in keys:
    q = read(k, 0)
    failed = [c for c in checks(q, "peak_lock") if c["status"] == "fail"]
    regimes = set(c["family"] for c in failed)
    controls[k] = q["reward"]
    if k in keys[:3]:
        assert len(failed) == 12 and len(regimes) == 4
        assert all(c["status"] == "pass" for c in checks(q, "ode_exact"))
        if k != "r0_winner":
            assert all(c["status"] == "pass" for c in checks(q, "cache_consistency"))
        else:
            assert all(
                c["details"]["mass_error"] > 2e-8
                for c in checks(q, "cache_consistency")
            )
    if k == "standalone_bypass":
        assert q["counts"]["fail"] == 2 and all(
            c["status"] == "fail" for c in checks(q, "aux_operator")
        )
    report += (
        f"| {k} | {q['counts']['pass']}/49 | 0.0 | "
        + (
            f"{len(failed)} | {len(regimes)} | {scores(q['summary']['channel_means'])}"
            if k != "nop"
            else "— | — | No implementation"
        )
        + " |\n"
    )
report += """
The table gives the maximum across channels and histories at each horizon. The winner passes the first horizon and the strong control passes the first two in every regime. Both fail later even if conservation were ignored.

| Control | Regime | Limit | H1 | H2 | H3 | H4 | H5 | H6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k in keys[:2]:
    q = read(k, 0)
    for regime, lim in q["summary"]["lock_max"].items():
        series = [
            c["details"]["trajectory"]
            for c in checks(q, "peak_lock")
            if c["family"] == regime
        ]
        maxima = [max(max(x[n]["scores"]) for x in series) for n in range(6)]
        assert max(maxima[: 1 if k == keys[0] else 2]) <= lim < max(maxima)
        report += (
            f"| {k} | {regime} | {lim:.3f} | "
            + " | ".join(f"{v:.4f}" for v in maxima)
            + " |\n"
        )
report += """
## Oracle and independent checks

The oracle integrates chronological forward sensitivities with DOP853. To meet the column-sum constraint it includes each inverse-squared young panel weight vector in U and the value transmission column sums in V. The associated weighted projectors then preserve the required linear forms. It optimizes the remaining directions by differentiating both the calibrated projections and the six-stage replay, using successively higher even powers to approximate a maximum.

The verifier extends the prior independent grader. Hidden references were recomputed using sixth-order Magnus and Fréchet derivatives, at least 48 steps per epoch and at most five generations per step. The verifier propagates separate cumulative branch and transfer arrays and computes pulse probabilities copy by copy. The oracle uses a combined affine column and binomial convolutions. The independent constant-epoch complex-step test in audit.py has scaled error below 4.5e−13. A directional difference checks the full derivative. The two replay calculations agree to within 1.7e−13 scaled across both suites. See r1/audit.log.

Development uses seed 33017. A second calibration draw used 46723. Validation seed 554794466 was drawn after freezing the limits and algorithm. Each suite uses three exposure levels in each of four demographic families with independently perturbed epoch lengths, slopes and probes. The families model a population crash, reversing exchange, a founder event and repeated isolation with contact. The new seed tests variations within these families. It does not establish feasibility for all conceivable histories within the broad input bounds.

## Measured margins

Each entry gives score and percent headroom, computed as 100 × (1 − score / limit). Regime rows use the worst history for each channel. The pooled row uses all 12 histories. Numerical consistency checks are pass/fail invariants and resource caps are separate from these 25 performance metrics.

| Suite | Gate | Limit | Value | A size | B size | A→B | B→A |
|---|---|---:|---:|---:|---:|---:|---:|
"""
margins = []
runs = {}
for suite in ("dev", "validation"):
    q = read(suite + "1", 1)
    repeat = read(suite + "2", 1)
    assert checks(q, "peak_lock") == checks(repeat, "peak_lock")
    assert checks(q, "cache_consistency") == checks(repeat, "cache_consistency")
    for n, o in enumerate([q, repeat], 1):
        assert o["counts"]["pass"] == 49
        assert o["summary"]["elapsed_sec"] <= 580 / 4
        runs[suite + str(n)] = o
    for label, limit in [
        *q["summary"]["lock_max"].items(),
        ("pooled", q["summary"]["lock_mean"]),
    ]:
        if label == "pooled":
            vals = q["summary"]["channel_means"]
        else:
            values = [x["scores"] for x in q["histories"] if x["regime"] == label]
            assert len(values) == 3
            vals = list(map(max, zip(*values)))
        gaps = [100 * (1 - x / limit) for x in vals]
        margins.extend(gaps)
        report += (
            f"| {suite} | {label} | {limit:.3f} | "
            + " | ".join(f"{x:.5f} ({y:.2f}%)" for x, y in zip(vals, gaps))
            + " |\n"
        )
assert len(margins) == 50 and min(margins) >= 15 and max(margins) <= 24
report += """
Both repeat pairs match exactly across all trajectory scores and consistency records. The runtime factor uses the tighter 580 s computation limit. Docker used two CPUs, all four thread caps, a 3 GiB memory cap, no network and automatic removal.

| Oracle | Passed | Reward | Verifier seconds | Factor | Peak RSS MiB | Worst scaled dynamics error | Worst mass error |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for name, q in runs.items():
    sec = q["summary"]["elapsed_sec"]
    err = max(
        v
        for c in checks(q, "ode_exact")
        for k, v in c["details"].items()
        if k.startswith("e_")
    )
    report += f"| {name} | 49/49 | 1.0 | {sec:.3f} | {580 / sec:.2f}× | {q['summary']['peak_rss_mib']:.2f} | {err:.3g} | {peak(q, 'mass_error'):.3g} |\n"
report += """
## Reproduction and handoff

From the private authoring directory run the following with the current task tree.

```bash
./run build
./batch dev1 dev2 validation1 validation2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
docker rmi -f bmebench-a-bme-233-bioinformati-faster-inference-of-c:r1 || true
python3 -B handoff.py
python3 -B r1/summary.py
```

Each run uses the task test.sh entry point and records results in r1/*.json and r1/*.log. The validation mount changes only the reference archive. The verified-tests copy preserves the Round 1 grader before any independent Role B changes. To regenerate a fixture, run `./run env PYTHONPATH=/tests:/workspace python3 -B /private/r1/reference.py SEED` with the chosen integer and redirect stdout to an NPZ file. The run script uses the required r1 tag. The public image contains only the package, contract and shape smoke. The fixed wrapper and operators match their pinned sources and the Harbor configuration parsed successfully. These are direct Docker measurements. Independent Role B testing and a fresh frontier-agent attempt remain outstanding.
"""
Path("A-REPORT.md").write_text(report)
status = dict(
    status="ready_for_b",
    round=1,
    task_id=meta["task_id"],
    subdomain=meta["subdomain"],
    stack=meta["stack"],
    gpu_required=False,
    repo_url=meta["repo_url"],
    commit_sha=meta["head_sha"],
    real_system_mechanisms=[
        "finite-sample continuous migration with changing effective sizes",
        "six occurrences with five directed admixture pulses",
        "propagated mutation spectrum and four log sensitivities",
        "mass-preserving calibrated tangent cache",
    ],
    wrong_controls_failed=5,
    strong_baseline_failed_regimes=4,
    controls=controls,
    oracle={
        k: dict(
            reward=q["reward"],
            passed=q["counts"]["pass"],
            elapsed_sec=q["summary"]["elapsed_sec"],
        )
        for k, q in runs.items()
    },
    dev_seed=33017,
    validation_seed=554794466,
    headroom_percent=[min(margins), max(margins)],
    minimum_runtime_factor=min(
        580 / q["summary"]["elapsed_sec"] for q in runs.values()
    ),
    evidence="r1/",
)
Path("A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
