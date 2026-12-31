from pathlib import Path
import json
import shutil
import sys
from check import controls, labels, a, d, t, load

e = json.loads((d / "evidence.json").read_text())
for k in controls + labels:
    assert e[k] == load(k)
for k in labels:
    assert e[k]["minimum"] >= 15 and e[k]["maximum"] <= 24
for k in controls:
    for fn in ("run.log", "reward.txt", "results.json"):
        shutil.copyfile(d / k / "logs" / fn, a / "a-controls" / k / fn)
q = e["dev"]
repeat = e["repeat"]
assert all(repeat[k] == q[k] for k in ("regimes", "pooled", "max_res", "max_disp"))
body = """# Role A · Round 1

## Task and scope

This is one deterministic CPU search policy in a multicoil MRI reconstruction loop. Upstream commit `fa01135ae6032375771bbb30f70a81cbc4599ddf` supplies the acquisition, projection and diversity-search design. See `PROVENANCE.md` for the mapping and `UPSTREAM-LICENSE` for redistribution. The archived and current engine and physics hashes agree. They retain centered Cartesian encoding, coil adjoints, finite CG, measured-line replacement, radius projection and sequential differentiated box-feature updates. The reference consumes corrected images in both feedback rounds. The synthetic follow-up model, explicit patch features and quantitative targets are benchmark adaptations. No clinical accuracy or detector-training claims are made.

## Structural change

The previous winner fit a smooth complex field and four in-phase foci under a row-wise SENSE model. The new acquisitions put multiple boxes on common readouts. All six sites have signed local quadrature signal, with separate shapes and centers. Only three to five also carry an in-phase contrast change. A first-order registration residual along anatomical gradients, smooth scanner drift and random high-noise acquired lines compete with those local components. Magnitude-only detection can mistake phase for contrast. Suppressing phase also destroys true tissue in inactive boxes.

Four strata span 4/25, 3/22, 4/20 and 3/17 coils/sampled columns with different views, masks, displacement, phase and noise distributions. Each contains 48 freshly generated slices. The verifier checks five equally aggregated losses both per stratum and pooled. It also tests unnormalized displacement and measurement consistency on every final image and on four boundary probes. Bracket includes endpoint error and spatial half-difference fidelity, so projection-equivalent distortions cost extra. The pooled limits are below the averages of the individual ceilings. The 3 GiB verification budget, two CPUs, per-worker timeouts and 600 second full timeout are resource constraints. The public smoke uses only a small artificial input.

The oracle uses a shared displacement and drift subspace, complex unmixing, coupled real Gauss–Newton updates for both channels and a residual shape correction. It compensates noise in weakly measured modes and calibrates contrast through the two engine feedback rounds. The strong baseline uses the same joint motion and phase fit with elliptical profiles and gradient-supported contrast feedback. It achieves a lower pooled acquisition residual than the reference, but loses spatial fidelity. The static control applies a fixed region gain to a regularized SENSE estimate. The standalone control submits two independently regularized reconstructions through valid hooks. The no-op submits the untouched starter.

## Recovery and replay

`r1/recover.py` replays the eight recorded writes and edits from the winning trial into `a-controls/r0_winner/method.py`. It checks the 22,559 bytes and 454 lines recorded just before the final edit. The final source has 22,442 bytes, 452 lines and SHA-256 `59d9f8fba6dd75589ac5e2fd498511b7c49c1195876f52c88b6a1fdfa47eedc3`. Docker replay using the archived verifier scored 1.0 and matched all 60 original stratum measurements, five pooled values and both maxima at logged precision. See `r1/replay-proof.json` and `r1/replay/`. The Round 1 run log records the identical method hash. It passed the 13 integrity, determinism, boundary, resource and hard-limit checks and failed every stratum plus all five pooled losses. The drop to 0.0 therefore comes from reconstruction errors.

## Docker evidence

`r1/docker.sh` uses the requested native ARM64 image tag, automatic removal, 2 CPUs, four thread variables set to 2, a 4096 MiB container limit and disabled network. The test entry point pins each of two workers to one thread. `r1/run.sh` executes the official solve script or copies one unchanged control, then runs the full verifier. Wall time is measured around the entire test entry point. Each run has separate logs. All policies passed integrity and replay checks.

| Run | Reward | Passed | Failed strata | Wall s | Peak MiB | Detail | Edge | Spill | Bracket | Residual |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k in labels + controls:
    r = e[k]
    body += (
        f"| {k} | {r['reward']} | {r['counts']['pass']}/{r['counts']['total']} | {r['failures'] or 'none'} | {r['wall']:.3f} | {r['peak_mem_mb']} | "
        + " | ".join(f"{v:.6f}" for v in r["pooled"].values())
        + " |\n"
    )
body += """
## Oracle headroom

Each entry is 100 × (1 − value / ceiling). These are percentages from the full-precision reports. The physical columns below use the larger of the main and boundary maxima. Compute and memory are reported separately.

| Run | Scope | Detail | Edge | Spill | Bracket | Residual |
|---|---|---:|---:|---:|---:|---:|
"""
for k in labels[:-1]:
    for scope, row in e[k]["headroom_pct"].items():
        body += f"| {k} | {scope} | " + " | ".join(f"{v:.3f}" for v in row.values()) + " |\n"
body += """
| Run | Displacement margin % | Measurement margin % | Runtime factor |
|---|---:|---:|---:|
"""
for k in labels:
    r = e[k]
    body += f"| {k} | {r['physical_pct']['max_disp']:.3f} | {r['physical_pct']['max_res']:.3f} | {r['runtime_factor']:.2f}× |\n"
body += """
## Reproducibility and fairness

Development used main seeds 804332 and 283901. The packaged verifier uses 804332 and boundary seed 558101. The independent main and boundary seed pairs were drawn after freezing `r1/frozen.sha256`. They are recorded in `r1/fresh-seeds.txt`. The two private verifier copies differ only in their seed defaults. The full repeat matched development across all reported reconstruction values. Results apply to these tested seeds.

Run `python3 r1/check.py` from this directory to rebuild the numerical evidence. Each candidate directory also contains the raw report and reward. Both starter and oracle passed the smoke check. `r1/invariants.py` independently checked all 196 cases for tensor and geometric consistency, coil normalization, support, Torch forward-model agreement and analytical responses to exact, collapsed, biased, swapped and quadrature-distorted alternatives. The blind text and symlink audit regenerated `PUBLIC-HANDOFF.md`. Worker input contains only acquisition tensors. The parent retains the truth and computes losses separately. The worker and integrity checks assume compliance with the documented restrictions on process and filesystem access.

The earlier B and C reports refer to Round 0. The Round 1 package is ready for independent verification.
"""
(a / "A-REPORT.md").write_text(body)
status = json.loads((d / "round0-status.json").read_text())
status.update(
    round=1,
    status="ready_for_b",
    wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=len(e[controls[1]]["failures"]),
    oracle_runs={k: e[k]["reward"] for k in labels},
    r0_winner_reward=e["r0_winner"]["reward"],
    controls={k: e[k]["reward"] for k in controls},
    headroom_pct=[min(e[k]["minimum"] for k in labels), max(e[k]["maximum"] for k in labels)],
    min_runtime_factor=min(e[k]["runtime_factor"] for k in labels),
    evidence="r1/evidence.json",
)
status["real_system_mechanisms"][2] = (
    "joint residual displacement, scanner drift, local quadrature and focal contrast inference"
)
(a / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
