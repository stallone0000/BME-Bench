# Role A verification report

## Decision

Ready for Role B on CPU. The final image is `bmebench-a-bme-127-npjdigitalme-bridging-data-gaps-of:dev` (ARM64, image ID in `runs/build.log`). Direct Docker verification used the specified root base, no network, no GPU request, two CPU cores and a 3 GiB memory and swap ceiling. No dependency installation was required. Peak cgroup memory for the two reference runs was 823.69 MiB. The slower full test script took 18.590 s, giving 32.3× timeout headroom. Both runs produced identical 12 × 4 scores, pooled results and maxima. This is a Docker gate with engineered controls. No live frontier solver trial or Harbor job was run.

## Engineering task and execution evidence

The task extends the paper's inverse-prevalence sampling step to a deterministic compressed replay distribution. It asks which four stays per source to retain and what conditional mass to give each. The service must preserve separate death and survival fractions in every source. The four response blocks test multihour physiology, mortality risk, adversarial sensitivity to time-local sensor offsets, and discriminator update fidelity. Equal condition mass cancels from the normalized defects. No leaderboard, patient outcome accuracy goal, or tuning against an unknown test label is involved.

* `tests/phantoms.py` produces 46 condition nodes per case, including a 13-stay target. Simulated circulatory, respiratory, renal and febrile trajectories drive six hourly channels, observed with sensor noise, case mix shifts and missing chart entries. The binary endpoint is case-control sampled from synthetic severity and context. These are engineering phantoms, without clinical validity claims.
* The original tensor graph model scores the diagnosis, record and drug relations. Its fitted entity vectors select 14–16 source cohorts. The original LSTM and decoder perform 12 fixed full-batch forecast updates, then the conditional discriminator and model take ten opposing update pairs. Synthetic checkpoints are generated once per case by the trusted verifier. No quantity depends on reaching neural convergence. The two extensions inherit the actual upstream model and sampler, with deterministic allocation replacing the latter's random draw. See PROVENANCE.md for the source mapping and differences.
* The verifier hashes the fixed modules. Its worker receives the checkpoint and source tensors and must return the ordered IDs, four response matrices and weights. The parent independently computes the response matrices with prefix evaluation, output perturbations, sensor gradients and a bias hook on the real networks. Scores use these trusted values. The standalone control passes its local interface smoke yet leaves the required extension path unresolved. Both static and competent controls pass the entire structural audit.
* The reference centers each response within condition and outcome and scales by finite-population dispersion. It ranks admission swaps by the change after reoptimizing masses across the entire support. A shared equality-constrained inverse gives rank-two updates. A penalty handles trial boundary excursions before bounded continuous refinement and four-block balancing. This couples support selection to weight changes across conditions. The reference uses only the supplied input and fixed global search settings.
* Private `gate.sh` runs each control and reference in a fresh `docker run --rm` container with read-only tests, solution and control mounts. Final evidence is in `runs/`. Development diagnostics in `calibration/` predate the final limits and do not count toward the gate. One public synthetic shape check is included. The private provenance file records the upstream license and the need for a release review.

## Numerical limits

Headroom is (ceiling − result) / ceiling. The last column also gives the percentage relative to the result. Both conventions fall inside the requested interval.

| Measure | Lock | Reference | Ceiling | Headroom | Relative to result |
|---|---|---:|---:|---:|---:|
| Forecast | rms | 0.0179973543 | 0.0220 | 18.19% | 22.24% |
| Mortality | rms | 0.0361814117 | 0.0440 | 17.77% | 21.61% |
| Calibration | rms | 0.0200876668 | 0.0245 | 18.01% | 21.97% |
| Domain | rms | 0.0157638579 | 0.0192 | 17.90% | 21.80% |
| Forecast | max | 0.0307177858 | 0.0375 | 18.09% | 22.08% |
| Mortality | max | 0.0518048168 | 0.0630 | 17.77% | 21.61% |
| Calibration | max | 0.0342308942 | 0.0418 | 18.11% | 22.11% |
| Domain | max | 0.0270230342 | 0.0330 | 18.11% | 22.12% |

| Hard invariant | Requirement | Both references |
|---|---|---|
| Sources | Exact order and membership | 12/12 |
| Responses | All entries of 18, 22, 18, 12 columns within specified tolerances | 12/12 |
| Record count | One death and three survivors per source | 12/12 |
| Weights | Nonnegative finite, active range 0.055–0.50 within 1e-9 | 12/12 |
| Outcome fractions | Each source and outcome within 1e-8 | 12/12 |
| Workspace | Fixed module digests and required subclasses | Pass |

## Mechanical controls

F, M, C and D denote the four blocks in contract order. Counts require at least two simultaneous individual-limit violations. A structural rejection cannot receive quantitative scores.

| Run | Reward | Failed pooled axes | Cases with ≥2 failures | Seconds | Peak MiB | Finding |
|---|---:|---|---:|---:|---:|---|
| nop | 0.0 | n/a | n/a | 5.022 | 753.16 | Starter raises NotImplementedError |
| standalone_bypass | 0.0 | n/a | n/a | 3.830 | 753.57 | Working external implementation ignores extension points |
| decoupled_or_static | 0.0 | FMCD | 12 | 7.128 | 798.40 | Within-stratum nearest centroids |
| strong_competent_baseline | 0.0 | FMCD | 10 | 9.941 | 820.82 | 16 restarts, up to 8 exchange sweeps each, bounded joint refit after each sweep |
| oracle1 | 1.0 | none | 0 | 14.038 | 823.69 | Clean reference |
| oracle2 | 1.0 | none | 0 | 18.590 | 823.63 | Clean repeat |
| sign_flip | 0.0 | n/a | n/a | 3.009 | 783.55 | Extra check caught reversed sensor gradient |
| unbounded | 0.0 | n/a | n/a | 3.197 | 783.46 | Extra check caught full bank retention |

The competent baseline uses the same exact gradients as the reference. It centers and variance-normalizes all 70 coordinates, weights the blocks by their published pooled tolerances, searches all valid one-record replacements for each slot at fixed current masses and solves a bounded quadratic problem across all sources between sweeps. Its shortcoming is evaluating exchanges before the subsequent mass redistribution. No errors were injected in the four gate controls. The last two runs are separate negative tests.

| Scored implementation | Pooled F / M / C / D | Worst F / M / C / D |
|---|---|---|
| decoupled_or_static | 0.86288133 / 0.87704667 / 0.63597795 / 1.17040720 | 1.30755043 / 1.59771373 / 1.07198599 / 2.15701843 |
| strong_competent_baseline | 0.05699259 / 0.15919046 / 0.05372102 / 0.04136295 | 0.08851959 / 0.21603344 / 0.08298833 / 0.06657836 |
| oracle1 | 0.01799735 / 0.03618141 / 0.02008767 / 0.01576386 | 0.03071779 / 0.05180482 / 0.03423089 / 0.02702303 |

| Case | Regime | Sources | Reference F / M / C / D | Competent F / M / C / D | Competent failed axes |
|---:|---|---:|---|---|---|
| 0 | late shock | 14 | 0.01297146 / 0.03165011 / 0.01143697 / 0.01249897 | 0.03376673 / 0.20061598 / 0.03757978 / 0.01596869 | M |
| 1 | early hypoxemia | 15 | 0.01473450 / 0.03121348 / 0.01527451 / 0.02702303 | 0.03468653 / 0.18871082 / 0.08298833 / 0.04650481 | MCD |
| 2 | rebound fever | 14 | 0.03071779 / 0.04718120 / 0.02819932 / 0.02032391 | 0.06530457 / 0.11178051 / 0.03809990 / 0.02612945 | FM |
| 3 | renal drift | 16 | 0.01374937 / 0.04334043 / 0.03423089 / 0.01526086 | 0.02288315 / 0.13310070 / 0.04937619 / 0.05286094 | MCD |
| 4 | mixed failure | 15 | 0.02269940 / 0.03891258 / 0.02795516 / 0.01112174 | 0.08081269 / 0.13003340 / 0.06153488 / 0.04071045 | FMCD |
| 5 | sparse ward | 14 | 0.02209383 / 0.05180482 / 0.02245357 / 0.02114655 | 0.05596916 / 0.21603344 / 0.05720663 / 0.06657836 | FMCD |
| 6 | shock recovery | 16 | 0.01648217 / 0.03041083 / 0.01439022 / 0.01216770 | 0.05931370 / 0.12812847 / 0.06236425 / 0.01961356 | FMC |
| 7 | oxygen relapse | 15 | 0.01028295 / 0.01904286 / 0.00901458 / 0.01724325 | 0.07554291 / 0.15102771 / 0.03700097 / 0.04234759 | FMD |
| 8 | febrile shock | 16 | 0.01082676 / 0.01183406 / 0.01253302 / 0.00541001 | 0.04467128 / 0.13195253 / 0.02864814 / 0.04768745 | FMD |
| 9 | delayed injury | 14 | 0.01762267 / 0.03899283 / 0.01543652 / 0.01114145 | 0.08851959 / 0.18950050 / 0.05428568 / 0.02534503 | FMC |
| 10 | abrupt distress | 15 | 0.01405525 / 0.02364349 / 0.01188717 / 0.01216939 | 0.04583212 / 0.12586105 / 0.07359319 / 0.05533882 | FMCD |
| 11 | multisite shift | 16 | 0.01904565 / 0.04386102 / 0.02001098 / 0.01148130 | 0.03203558 / 0.16143631 / 0.03068136 / 0.01972625 | M |
