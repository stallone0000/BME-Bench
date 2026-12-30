# Round 1 engineering report

## Decision

Ready for independent Role B verification. The archived Round 0 trial earned 1.0. The identical submission now earns 0.0 on numerical performance in all 12 regimes. Both the development and fresh-seed oracle runs passed twice. The five negative controls all earned 0.0. These Docker results measure the implemented controls. A new blind solver success rate remains unknown.

## System and grounding

CPU-only T01_BSP, neuro-signal, ARM64. See PROVENANCE.md for the pinned paper sections and source lines. Upstream commit 776d73efa7718c2bd6675581dbcbb7f04870596d was checked locally. The original license remains byte-identical and restricts redistribution and use to non-commercial purposes.

* The release's 60-lead template, parity groups and align_eeg define acquisition order and group labels. The cue selects one of three protocol banks paired with the shared bank. Frozen coarse regional means and fine electrode filters define synthesis. Hooks before both PyTorch activations independently measure the basis response across six geometries and two live calibrations.
* MaskedWindow executes patchification, zero-token masking and inverse patchification on the device readings. The upstream regional loss scores reconstructed voltage. The actual SpatialLearner evaluates GELU and GroupNorm on both branch voltages and their sum. All retained leads enter scoring even during erasure.
* The streaming sensor model is a synthetic engineering extension. A 10-second session has 100 sequential 20-sample callbacks. No callback receives a view of later data or dynamics. The runner copies each return immediately. Fractional delay, group resynchronization, reference pickup, continuously evolving electrode offsets and intermittent contact faults interact across packet losses. A public two-frame smoke test checks the interface only.
* architecture.md gives the design history and numerical method. The oracle uses the pilot response and the full joint boundary distribution of the neural, reference and electrode states. No access to fixture files, seeds or labels is required. The public description defines the forward model and scoring without prescribing the inverse. This task does not train a model or claim clinical validation.

## Release evidence

An earlier validation seed (161242088463250) passed twice but had 25.81% and 24.11% worst-regime headroom on Shared and Selected. It became calibration data. Their regime ceilings changed from 1.58 and 1.48 to 1.535 and 1.46. The oracle, data generator, scoring definitions and other ten ceilings were held fixed. The first freeze and logs are kept in pilots/r1/first-freeze.

The release scripts ran in isolated containers from bmebench-a-bme-206-neurips-brainpro-process-condition:r1 with two cores, all four thread limits at two, 3 GiB memory and networking disabled. verify.sh installs the candidate and runs the same tests/test.sh on every control. A numeric suite argument changes only the master seed in a temporary verifier copy. frozen.sha256 covers all task files. public.py verifies the public handoff, license, resource configuration, exclusion list and all twelve ceilings. The earlier B and C reports cover Round 0. This is Role A evidence only.

Development seed 31409037 and fresh seed 85967272567553 each generated 12 × 28 independent sessions, 33,600 committed frames per complete run. The validation seed was drawn after the task hashes were frozen. Both repeats agreed exactly on all 72 regime scores and both aggregate vectors within each suite. The six axes are listed in metric-vector order below. Headroom is 100 × (1 − score/ceiling), checked before rounding.

| Axis | Pool limit | Dev | Margin | Fresh | Margin | Worst limit | Dev max | Margin | Fresh max | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined | 2.68 | 2.153958 | 19.63% | 2.135257 | 20.33% | 3.19 | 2.566176 | 19.56% | 2.505231 | 21.47% |
| Shared | 1.36 | 1.093687 | 19.58% | 1.070308 | 21.30% | 1.535 | 1.292451 | 15.80% | 1.210570 | 21.14% |
| Selected | 1.26 | 1.007494 | 20.04% | 0.991992 | 21.27% | 1.46 | 1.130630 | 22.56% | 1.113987 | 23.70% |
| Increment | 1.035 | 0.832246 | 19.59% | 0.832565 | 19.56% | 1.105 | 0.889448 | 19.51% | 0.912984 | 17.38% |
| Features | 0.178 | 0.143491 | 19.39% | 0.142270 | 20.07% | 0.198 | 0.159553 | 19.42% | 0.157455 | 20.48% |
| Seam | 2.32 | 1.861600 | 19.76% | 1.873339 | 19.25% | 2.49 | 2.027791 | 18.56% | 1.977368 | 20.59% |

| Oracle suite | Reward | Checks | Verifier s | Wall s | 580 s guard / wall | RSS MiB | Max amplitude µV | Max map error | Replay error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev 1 | 1.0 | 35/35 | 38.57 | 40 | 14.50× | 549.57 | 194.878 | 3.6e-15 | 0 |
| Dev 2 | 1.0 | 35/35 | 39.203 | 40 | 14.50× | 547.99 | 194.878 | 3.6e-15 | 0 |
| Fresh 1 | 1.0 | 35/35 | 39.199 | 41 | 14.15× | 547.55 | 225.539 | 3.6e-15 | 0 |
| Fresh 2 | 1.0 | 35/35 | 39.232 | 40 | 14.50× | 547.08 | 225.539 | 3.6e-15 | 0 |

All measured continuous margins are 15.80%–23.70%. The slowest reported whole-second wall measurement leaves 14.15× under the inner guard and 14.63× under the verifier allocation. Hard requirements are binary. Limits are 1000 µV, 1e−10 map error, 1e−9 µV replay error, and 3072 MiB peak RSS. The unchanged file checks, live parameter sensitivity, input immutability, dtype, shape and finiteness checks passed on all oracle runs.

## Discrimination

The previous winner was recovered from the final numbered source listing and both later edits, including its thread control. The preserved module has the original callbacks and frozen prefix. See a-controls/r0_winner/README.md for evidence hashes. Its whole-window gain, AR and packet likelihood calculations execute unchanged on each delivered frame. They lack inter-frame state and the delayed observation model. The strong baseline keeps the new robust transfer estimation and complete within-frame solver, with scalar electrode filters between frames. The static control uses the correct adjoint and noise-weighted ridge reconstruction with a reference. The standalone program runs a weighted pseudoinverse and temporal filter outside the model. It never supplies the required methods. The no-op leaves the image untouched.

Scores marked ≥ are lower bounds obtained by assuming zero error for all remaining sessions once all six regime budgets are already exceeded. Each such failure is irreversible by nonnegativity. The no-op and standalone controls stop at the missing implementation. Their skipped cases do not count as numerical misses.

| Control | Reward | Checks | Sessions | Pooled vector | Pooled misses | Regimes missed | Regimes missing ≥2 axes | Wall s |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| r0_winner | 0.0 | 11/35 | 62 | ≥ 6.465415, 1.828829, 1.704813, 1.822787, 0.419232, 5.966997 | 6 | 12 | 12 | 48 |
| strong_competent_baseline | 0.0 | 19/35 | 336 | 2.795661, 1.639807, 1.583117, 0.827994, 0.164993, 1.821039 | 3 | 10 | 6 | 34 |
| decoupled_or_static | 0.0 | 11/35 | 19 | ≥ 6.896606, 3.082357, 3.031613, 4.022164, 0.259694, 6.975932 | 6 | 12 | 12 | 3 |
| standalone_bypass | 0.0 | 2/35 | 0 | — | — | — | — | 1 |
| nop | 0.0 | 2/35 | 0 | — | — | — | — | 1 |
| Strong on fresh | 0.0 | 18/35 | 336 | 2.829729, 1.717462, 1.571788, 0.828561, 0.166317, 1.835230 | 3 | 11 | 8 | 33 |

| Development regime | Oracle vector | Strong vector | Strong misses | R0 missed axes |
|---|---|---|---|---:|
| variable_montage | 1.995587, 1.080596, 0.895873, 0.793456, 0.132677, 1.726565 | 2.553916, 1.515461, 1.458945, 0.789966, 0.152337, 1.691416 | — | 6 |
| blink | 2.138804, 1.112662, 0.948515, 0.831574, 0.142730, 1.884770 | 2.898137, 1.602648, 1.713065, 0.826633, 0.168392, 1.839243 | Shared, Selected | 6 |
| overlap | 2.001578, 1.087997, 0.971974, 0.797662, 0.150839, 1.747861 | 2.784888, 1.777118, 1.603005, 0.793490, 0.174879, 1.707440 | Shared, Selected | 6 |
| bad_contacts | 2.257628, 1.134619, 1.098091, 0.843183, 0.153767, 1.940661 | 2.704623, 1.415131, 1.566285, 0.838516, 0.169895, 1.897774 | Selected | 6 |
| low_duty | 1.968876, 1.091504, 0.971789, 0.833128, 0.143522, 1.856079 | 2.587633, 1.701826, 1.618221, 0.829154, 0.164300, 1.817868 | Shared, Selected | 6 |
| sweeps | 1.839718, 0.956036, 0.961670, 0.842416, 0.129482, 1.849765 | 2.501860, 1.408166, 1.670693, 0.838114, 0.153170, 1.807508 | Selected | 6 |
| resync | 1.861910, 0.947503, 0.924898, 0.795975, 0.134727, 1.781688 | 2.565818, 1.742313, 1.480237, 0.792220, 0.158551, 1.745085 | Shared, Selected | 6 |
| small_montage | 2.004198, 1.123900, 0.985327, 0.848679, 0.138455, 1.885048 | 2.515813, 1.495586, 1.527955, 0.845011, 0.157693, 1.848854 | Selected | 6 |
| polarization | 2.566176, 1.292451, 1.130630, 0.822521, 0.155742, 1.904431 | 3.418364, 2.136656, 1.696395, 0.817581, 0.186312, 1.859964 | Combined, Shared, Selected | 6 |
| mixed_noise | 2.293435, 1.062737, 1.069839, 0.816181, 0.137623, 1.814195 | 2.782839, 1.486756, 1.457025, 0.811738, 0.155394, 1.772457 | — | 6 |
| fast | 2.235443, 1.006389, 0.967886, 0.889448, 0.139159, 1.899339 | 2.787607, 1.435246, 1.536833, 0.885849, 0.155544, 1.863168 | Selected | 6 |
| compound | 2.535253, 1.182399, 1.128074, 0.867109, 0.159553, 2.027791 | 3.275418, 1.804023, 1.640425, 0.862036, 0.179301, 1.981370 | Combined, Shared, Selected | 6 |

Full precision results, per-regime counts, timings and memory observations are in gates/*.log. The separate Docker audit in gates/audit.log checked all 12 regimes. It independently rebuilt the delayed observation matrix and posterior covariance, recomputed each loss, compared hook responses and masks, tested exact zero loss at truth and rejected malformed returns. Run public.py and report.py to recheck the recorded evidence. The verifier uses a shared Python process, with the public prohibition on caller inspection and runner changes. It does not provide an OS security boundary against a malicious root submission.
