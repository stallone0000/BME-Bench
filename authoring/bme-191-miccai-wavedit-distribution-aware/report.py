"""Verify frozen Docker evidence, then produce the private Role A handoff."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess

a = Path(__file__).resolve().parent
r = a / "records/r2"
t = a.parents[1] / "tasks" / a.name
spec = json.loads((a / "seed_spec.json").read_text())
subprocess.run(["sha256sum", "-c", str(r / "frozen.sha256")], check=True, cwd=t)
subprocess.run(["python3", str(a / "audit.py")], check=True)
fresh = (a / "r2/fresh.seeds").read_text().strip()
grader = (t / "tests/grader_main.py").read_text()
assert grader.replace("(106, 1207)", fresh) == (a / "r2/fresh.py").read_text()
assert set(ast.literal_eval(fresh)).isdisjoint(
    {int(x.split()[0]) for x in (r / "calibration.log").read_text().splitlines()}
)


def load(name):
    raw = json.loads((r / (name + ".json")).read_text())
    log = (r / (name + ".log")).read_text()
    assert "reward=" + str(raw["reward"]) in log
    assert raw["reward"] == float(all(c["passed"] for c in raw["cases"]))
    assert not any(c["name"] == "evaluator_runtime_error" for c in raw["cases"])
    assert raw["counts"]["total"] == len(raw["cases"]) == 89
    return raw


def by_name(raw):
    return {c["name"]: c for c in raw["cases"]}


def locks(raw):
    return {c["name"]: c["details"] for c in raw["cases"] if "ratio" in c["details"]}


def failed_regimes(raw):
    return [k for k, v in raw["families"].items() if k.startswith("regime_") and not v["passed"]]


def max_margin(raw):
    return [v["headroom_pct"] for v in locks(raw).values()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_aggregation(raw):
    rows = [
        c for c in raw["cases"] if c["name"].endswith("_commit") and c["family"].startswith("regime_")
    ]
    assert len(rows) == 36 and all(c["passed"] for c in rows)
    stats = locks(raw)
    for ax in ("intensity", "detail", "monitor", "memory", "axial"):
        vals = [c["details"]["metrics"][ax] for c in rows]
        assert abs(sum(vals) / 36 - stats["pooled_mean_" + ax]["value"]) < 1e-15
        for regime in ("standard", "thick", "focal", "cortical", "noisy", "multiscale"):
            sub = [v for v, c in zip(vals, rows) if c["family"] == "regime_" + regime]
            assert len(sub) == 6 and max(sub) == stats[regime + "_max_" + ax]["value"]
    for row in stats.values():
        assert abs(100 * (1 - row["value"] / row["ceiling"]) - row["headroom_pct"]) < 1e-10


oracle = {}
memory = []
margins = []
for suite in ["dev", "fresh"]:
    for rep in (1, 2):
        tag = f"oracle-{suite}-{rep}"
        raw = load(tag)
        assert raw["reward"] == 1 and raw["elapsed_sec"] <= 540 / 4 and len(locks(raw)) == 35
        assert by_name(raw)["interleaved_repeat_determinism"]["details"]["max_diff"] == 0
        assert all(
            c["details"]["probe_calls"] == 32 for c in raw["cases"] if c["name"].endswith("_commit")
        )
        verify_aggregation(raw)
        if rep == 1:
            first = raw
        else:
            assert first["cases"][:-1] == raw["cases"][:-1]
        rss = raw["cases"][-1]["details"]
        memory.append(100 * (1 - rss["combined_rss_mib"] / rss["limit_mib"]))
        margins += max_margin(raw)
        oracle[tag] = dict(
            reward=raw["reward"],
            seconds=raw["elapsed_sec"],
            checks=raw["counts"]["pass"],
            rss_mib=rss["combined_rss_mib"],
        )
assert min(margins + memory) >= 15 and max(margins + memory) <= 24
dev = locks(load("oracle-dev-1"))
val = locks(load("oracle-fresh-1"))
runmax = max(x["seconds"] for x in oracle.values())

controls = {}
for name in (
    "r1_winner",
    "adapted_winner",
    "strong_competent_baseline",
    "decoupled_or_static",
    "standalone_bypass",
    "nop",
):
    raw = load(name + "-dev-1")
    assert raw["reward"] == 0
    controls[name] = raw
    if len(locks(raw)) == 35:
        verify_aggregation(raw)
    if name in ("decoupled_or_static", "standalone_bypass"):
        assert len(locks(raw)) == 35 and all(v["ratio"] > 1 for v in locks(raw).values())
    if name == "standalone_bypass":
        assert not by_name(raw)["authentic_driver_and_probe_path"]["passed"]
        assert all(
            c["details"]["probe_calls"] == 0 for c in raw["cases"] if c["name"].endswith("_commit")
        )

    if name in ("strong_competent_baseline", "adapted_winner"):
        assert len(locks(raw)) == 35 and len(failed_regimes(raw)) >= 4
        assert all(c["passed"] for c in raw["cases"] if "ratio" not in c["details"])
strong = locks(controls["strong_competent_baseline"])
for name in ["strong_competent_baseline", "adapted_winner"]:
    assert all(
        c["details"]["probe_calls"] == 32
        for c in controls[name]["cases"]
        if c["name"].endswith("_commit")
    )
assert all(not v["passed"] for k, v in by_name(controls["nop"]).items() if k.startswith("modified_"))
assert all(c["passed"] for c in controls["r1_winner"]["cases"] if c["family"] == "objective_unit_checks")
old = by_name(controls["r1_winner"])
orig = (
    a.parents[1]
    / "synth/harbor-jobs/bme-sol-bme-191-miccai-wavedit-d-r1-a1-1798616912/bme-191-miccai-wavedit-distribut__RsV6427/verifier"
)
prior = by_name(json.loads((orig / "results.json").read_text()))
assert float((orig / "reward.txt").read_text()) == 1.0
replay = json.loads((r / "prior-replay.json").read_text())
assert replay["counts"] == dict(total=82, **{"pass": 82}, fail=0)
assert (r / "prior-replay.log").read_text().strip() == "1.0"
for file in ["sampling.py", "objective.py"]:
    h = digest(a / "a-controls/r1_winner" / file)
    for trial in [old, prior, by_name(replay)]:
        assert trial["modified_" + file]["details"]["actual_sha256"] == h
errors = [c["details"]["line_error_1.0"] for k, c in old.items() if k.endswith("_c0_commit")]
assert len(errors) == 12 and min(errors) > 1.0e-9
axes = ["intensity", "detail", "monitor", "memory", "axial"]
refine = (r / "refine-dev.log").read_text().splitlines()
assert len(refine) == 36
refmax = [0.0] * 5
frac = 0.0
for line in refine:
    _, reg, _, *v = line.split()
    for k, ax in enumerate(axes):
        refmax[k] = max(refmax[k], float(v[k]))
        frac = max(frac, float(v[k]) / dev[f"{reg}_max_{ax}"]["ceiling"])
assert frac < 0.01

report = f"""# Round 2 engineering and verification

## Outcome

The archived Round 1 winner scored 1.0 on the prior task. The same files scored **0.0** in Round 2. The oracle passed 89/89 in each of four clean Docker runs. Its {len(dev)} accuracy ceilings have {min(margins):.2f}% to {max(margins):.2f}% headroom across development and fresh validation. The peak RSS margin was {min(memory):.2f}% to {max(memory):.2f}%. The slowest oracle verifier ran in {runmax:.2f} seconds, giving {540 / runmax:.2f}× against the inner watchdog and {600 / runmax:.2f}× against the task timeout.

The Round 1 B report was read in full before editing. This report covers Role A Docker verification on linux/arm64. Independent Role B verification and the next solver gate remain separate. No new frontier solver success rate is inferred from the controls.

## Physical system

The single synthesis task keeps the upstream Haar operators, volume path, signed score and uniform sampler starter. See PROVENANCE.md for source boundaries. A synthetic registered T1 atlas conditions an eight-band velocity service. This is numerical fidelity testing with synthetic phantoms and a surrogate head. It uses no patient data, trained checkpoint or clinical outcome claims.

Three Cartesian shots use changing real receive sensitivities. Previous parity pinning is invalid because each half-field cell contributes with a different gain. Conditioning the anisotropic Gaussian on all available rows produces a singular covariance. Each study loses one free degree of freedom per block at each commit. Fast local confidence feeds a slow slice-coupled response. Both affect velocity. Previous confidence also initializes the next slow state and modulates the conditioning atlas. Candidate and reference commit to separate streams. Neither the future rows nor dense targets enter the worker.

The private Fourier check in records/r2/physics.log compared independent full-resolution sensitivity modulation and FFT line selection against all four block encodings. Maximum discrepancy was 2.67e-15 or less. Replicated slice averaging preserved column sums to 1.78e-15. QR restricted precision and the conditioned covariance agreed within 7.29e-17. Reversing only the slice gradient changed the velocity by RMS 0.00146 to 0.00376. Removing the previous confidence while holding the atlas fixed changed the next images by RMS 4.10e-5 and 3.67e-5. Removing the atlas update changed them by 0.0408 and 0.0478.

## Accuracy and calibration

The oracle uses a QR complement and the eigensystem of the precision restricted to that complement. It integrates standardized free displacements against the Gaussian interpolation measure. Local radial interpolation with a constant trend supplies prediction and delayed correction. The triangular exponential response evolves both risk fields, then the terminal risk is recomputed from interpolated offsets, log variances and corrected states. All three outputs use the same 32 calls.

The reference independently integrates X, H and L directly using 10 + 16 DOP853 steps in warped time with a boundary at 0.9. The 312 versus 624 evaluation comparison advanced both streams independently for 36 development previews. Maximum changes in axis order were {", ".join(f"{v:.3g}" for v in refmax)}. The largest change relative to its regime ceiling was {100 * frac:.4f}%. See records/r2/refine-dev.log.

Calibration used four pairs of study seeds in records/r2/calibration.log, including the development pair (106, 1207). Each ceiling is the mean of the four matching statistics divided by 0.805 and rounded to three significant digits. The RSS cap is 1350 MiB against a pilot sum of about 1090 MiB. The service-call cap, exact data constraints and interface invariants are hard conditions. Headroom for a continuous ceiling is 100 × (1 − measured/ceiling). Only the dummy interface check enters the workspace.

The task digest manifest was written before drawing fresh seeds {fresh}. The sole validation override changes the scored seed pair in the grader. The unscored unit and replay fixtures remain the same. The report script checks file hashes, the one-line seed difference, all complete pooled and regime reductions and exact equality of all 88 non-resource cases between repetitions. Interleaved replay error was zero.

| Run | Passed | Reward | Seconds | RSS MiB | RSS margin | 540 s multiple |
|---|---:|---:|---:|---:|---:|---:|
"""
for tag, x in oracle.items():
    report += f"| {tag} | {x['checks']}/89 | 1.0 | {x['seconds']:.2f} | {x['rss_mib']:.2f} | {100 * (1 - x['rss_mib'] / 1350):.2f}% | {540 / x['seconds']:.2f}× |\n"
report += """
Every regime row uses the maximum over six previews for that axis. Pooled rows use the mean of all 36. The last column is the competent control error divided by the ceiling.

| Statistic | Ceiling | Dev | Margin | Fresh | Margin | Control ratio |
|---|---:|---:|---:|---:|---:|---:|
"""
for key, d in dev.items():
    v = val[key]
    report += f"| {key.replace('_', ' ')} | {d['ceiling']:.4g} | {d['value']:.6g} | {d['headroom_pct']:.2f}% | {v['value']:.6g} | {v['headroom_pct']:.2f}% | {strong[key]['ratio']:.3f} |\n"
report += """
## Discrimination

A blocked study has no error statistic for its missing commits. Only computed accuracy failures count in the last column.

| Control | Reward | Passed | Failed regimes | Failed measured ceilings |
|---|---:|---:|---:|---:|
"""
for name, raw in controls.items():
    scores = locks(raw)
    report += f"| {name} | 0.0 | {raw['counts']['pass']}/89 | {len(failed_regimes(raw))}/6 | {sum(d['ratio'] > 1 for d in scores.values())}/{len(scores)} |\n"
report += f"""
* **r1_winner** comes from transcript dump 67 and the final edit in item 70. Both source SHA-256 digests match the archived winning grader and the new worker preflight. See r2/recover.py and records/r2/recovery.log. All 12 first commits broke the measured-row constraint. Worst endpoint residual per study ranged from {min(errors):.5g} to {max(errors):.5g} against 1e-9. The original entry points and signed objective ran unchanged. A separate replay with the archived environment and grader passed 82/82 and scored 1.0 in Docker. See records/r2/prior-replay.json.
* **adapted_winner** ports the winner's graded grid, adaptive polynomial forecast, lagged correction and nested Gaussian risk quadrature to the new conditional bridge and both risk equations. See r2/adapt.py. It completed all 36 commits.
* **strong_competent_baseline** uses full conditional geometry, the measured trajectory, five-sample prediction, seven-sample correction, Gaussian product quadrature and a triangular exponential response with interpolated risk. It completed the full path with 32 queries per preview and passed every non-accuracy check.
* **decoupled_or_static** uses the oracle with the previous confidence held fixed at the service while integrating the returned confidence fields.
* **standalone_bypass** gives the analytic one-component posterior bridge and a residual-based confidence estimate with no learned-field calls.
* **nop** leaves the workspace untouched.

## Reproduction and boundaries

The frozen manifest, Docker build log, verifier JSON files and reward logs are in records/r2. The archived replay uses r2/replay.sh. The six controls include the separately run adapted winner. The first standalone run produced a verdict but its outer shell exited with a parsing error after a concurrent wrapper edit. The wrapper-transition files retain this superseded run. The scored standalone evidence is from a clean rerun. The r2/build.sh script uses the requested image tag. From this authoring folder run ./run.sh oracle dev 1 or ./run.sh oracle fresh 1 after the build. Each control name above can replace oracle on development. The r2/docker.sh wrapper sets the two-core limit, all four thread variables, network isolation, automatic removal and an exit trap. The private checks use the existing CPU-capable arm64 imaging stack. The worker communicates through a local socket using typed array frames. File hashes, call accounting, read-only data, probe limits and determinism are verified. Process separation assumes compliance with the documented evaluator-access rules and does not sandbox a hostile root user.

Rerun python3 report.py to audit evidence and regenerate the status and handoff. The pilot files predate final calibration. The files in r1 and the previous B and C reports are historical.
"""
(a / "A-REPORT.md").write_text(report)
status = dict(
    status="ready_for_b",
    round=2,
    task_id=a.name,
    subdomain="T03_MIC",
    stack="imaging-gpu",
    gpu_required=False,
    platform="linux/arm64",
    repo_url=spec["repo_url"],
    commit_sha=spec["head_sha"],
    verification="Role A Docker",
    regimes=6,
    studies=12,
    previews=36,
    axes=5,
    accuracy_locks=35,
    real_system_mechanisms=[
        "3D Haar T1 synthesis with changing shot sensitivities",
        "singular conditional Gaussian flow with exact measurement constraints",
        "coupled fast and through-plane slow risk with causal carry and atlas feedback",
        "32 shared calls per preview",
    ],
    controls={k: d["reward"] for k, d in controls.items()},
    wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=len(failed_regimes(controls["strong_competent_baseline"])),
    archived_r1_reward=1.0,
    verified_winner_hashes=True,
    oracle=oracle,
    headroom_pct=[round(min(margins), 4), round(max(margins), 4)],
    rss_headroom_pct=[round(min(memory), 4), round(max(memory), 4)],
    runtime_headroom=round(600 / runmax, 3),
    watchdog_headroom=round(540 / runmax, 3),
    deterministic_replay=True,
    records="records/r2",
    manifest_sha256=digest(r / "frozen.sha256"),
)
(a / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
print(report.splitlines()[4])
