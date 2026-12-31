# Round 1 engineering and discrimination report

## Scope and source grounding

This is one CPU task in T11_BHI on the neuro-signal stack. The system starts at the cached feature boundary. The public model is byte-identical to Round 0. Its numeric tokenizers, masked multihead attention, modality gather/scatter, intermediate fusion and fixed soft-tree readout run on corrected and central profiles. Removing a branch requires another forward pass on each side. The adapted upstream torch CoxLoss remains in the editable module. The grader checks both loss entry points and independently checks the tied risk sets, fitted slope and uncentered cumulative hazards on every center. See PROVENANCE.md for the adaptation and noncommercial attribution record. Local upstream HEAD was verified at b0331b68cf1a586e095198018de6144206f282ac.

The acquisition experiment, compact descriptors, synthetic clocks and paired service audit are benchmark extensions. They do not reproduce a clinical endpoint or claim clinical accuracy. No weights, patient records, GPU, network or auxiliary download are needed.

## Engineering change

A hidden export version now couples all three streams of a patient. Each version has its own affine channel mixing within each stream. Site technical effects vary jointly across streams, while disease factors include shared and stream-specific contributions. The historical and evaluation referral distributions move in opposite directions. Severity changes both pipeline assignment and imaging availability. Local readings can have sparse and burst errors even in the QC panel. A large change along a biological direction can be genuine. Treating every outlying measurement as a fault damages the preserve score, while leaving suspect measurements alone harms repair and downstream risk.

The audit uses six stress regimes with four independent centers each. Migration shifts version prevalence, referral couples severity and assignment, archive contaminates QC disproportionately, bursts concentrates faults in patient profiles, coverage increases missingness and rebuild combines higher mixing and noise with a steeper hazard. Each run sees 12,288 complete paired QC profiles and 61,440 patient profiles. The missingness support is immutable. The batch design permits aligned cross-stream evidence and transductive use of unlabeled profiles. It makes no online causality claim.

The reference separates central factors, protocol-dependent distortions and shared nuisance directions using the complete pairs. It evaluates competing robust reconstructions of each incomplete profile, then calibrates on restored historical scores. The public contract gives the observation model, interfaces, statistical objectives, comparison tolerances, scoring formulas, limits and resource rules. It omits the inference algorithm, parameters and seeds. The optional smoke check exercises shapes and masks only.

The verifier owns the model and central counterfactuals. A separate candidate process receives only public arguments over NumPy array streams with pickle disabled. An immutable model hash, upstream loss checks, exact support and bounds, and a repeated center after intervening calls complement the five continuous axes. The limit is 3072 MiB for the sum of grader and worker peak RSS, 550 seconds measured with a 560 second guard and 600 second outer budget. Worker isolation separates numerical state. It is not a security sandbox against arbitrary hostile code.

## Reconstructing the archived winner

The trial stored edits and a source listing. The four source-changing commands from zero-based trajectory indices 10, 20, 31 and 37 were replayed on the archived starter. The intermediate file matched the full listing at index 30. The final replay matched the candidate byte for byte with SHA-256 `443c4891c6471a01eb087456d1b4138b55195a29632712071d14a7f463b60d87`. Run `python3 a-controls/r0_winner/replay.py` to repeat this check. The original 2D endpoint still receives the same panel and patient shapes and cohort split. No compatibility edits or degraded hyperparameters were used.

In the first complete four-center regime, the archived winner passed the upstream and calibration checks and exceeded all five ceilings. Its errors were 0.12942520, 0.23955862, 0.18226166, 0.02514704 and 0.05763278 in table order. This independently establishes an accuracy failure even without the time guard.

A separate lower-bound proof uses only the first three regime vectors printed by Docker. The Repair values were 0.23955862, 0.22762855 and 0.20221159. The corresponding Withdrawal values were 0.05763278, 0.05061987 and 0.04528356. Subtracting 0.00000001 from every displayed value to allow for rounding, assigning perfect reconstruction to every remaining center and dividing the sums by six gives pooled lower bounds above 0.11156 and 0.02558 respectively. Both exceed the locked caps of 0.10100 and 0.02430. The private audit script checks these inequalities directly from the raw log.

Extending the same proof to the first five complete regimes rules out every pooled limit even with zero error in the sixth. Conservative lower bounds rounded down to six places are 0.111520, 0.212426, 0.168719, 0.021633, 0.048684 in table order. These are mathematical bounds only.

## Locked limits and validation

Headroom is 100 × (1 − error / limit). A regime lock binds at its coordinatewise worst regime. Values below are for display only. Development used base 30639875, with additional pilot bases 72148391 and 127431747. Pilot C passed but had 24.06% margin on worst-regime survival. The final ceilings for survival and withdrawal moved from 0.01750 and 0.03630 to 0.01730 and 0.03580. Only then was fresh validation base 446898091 drawn. The private validation copy differs solely in that base. No oracle change followed validation.

| Suite and lock | Preserve | Repair | Order | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled limit | 0.07060 | 0.10100 | 0.15250 | 0.01220 | 0.02430 |
| Every-regime limit | 0.08200 | 0.12200 | 0.16700 | 0.01730 | 0.03580 |
| Dev pooled | 0.05663779 | 0.08098966 | 0.12199681 | 0.00991458 | 0.01989791 |
| Dev pooled margin | 19.78% | 19.81% | 20.00% | 18.73% | 18.12% |
| Dev maximum | 0.06546929 | 0.09734640 | 0.12895489 | 0.01404637 | 0.02926678 |
| Dev worst margin | 20.16% | 20.21% | 22.78% | 18.81% | 18.25% |
| Fresh pooled | 0.05685661 | 0.08146300 | 0.12299695 | 0.00992957 | 0.02003633 |
| Fresh pooled margin | 19.47% | 19.34% | 19.35% | 18.61% | 17.55% |
| Fresh maximum | 0.06666073 | 0.09914646 | 0.13954150 | 0.01403769 | 0.03004178 |
| Fresh worst margin | 18.71% | 18.73% | 16.44% | 18.86% | 16.08% |

The independent private spot check uses another draw, dense inclusive risk sets and scalar minimization, explicit comparable pairs, and separate eligible-subject branch replays. It matched the grouped reference within 1e-6, matched all five scores to 1e-12 and gave exactly zero for central self-replay. Both starter and solved smoke checks ran on aarch64. See `a-controls/logs/spot.txt`.

## Control design

* The archived winner estimates gains, noise mixtures, patient distributions and sparse posteriors separately for each modality.
* The strong control shares the reference's robust protocol identification and joint version selection, then reconstructs each stream using its marginal biological basis and technical directions. This preserves the ability to identify the right version while testing whether the actual latent reconstruction also needs shared evidence.
* The static control fits robust panel modes and reweights residuals under one instrument model for each stream.
* The standalone regression control predicts all central descriptors with one multi-output ridge fit and keeps the exact calibration interface. The additional standalone predictor fits a regularized censored survival model and produces 1,536 three-horizon curves in its own self-test. It cannot replace the required service entry points.
* Nop uses the untouched image. No control changes the frozen model, scorer or hidden data.

## Final Docker evidence

| Suite | Run | Wall seconds | Combined peak MiB | 550 s / wall | Reward |
|---|---:|---:|---:|---:|---:|
| dev | 1 | 45.524 | 1153.0 | 12.08× | 1.0 |
| dev | 2 | 52.613 | 1153.7 | 10.45× | 1.0 |
| fresh | 1 | 52.900 | 1152.8 | 10.40× | 1.0 |
| fresh | 2 | 58.282 | 1155.0 | 9.44× | 1.0 |

All four oracle runs passed 41/41. Complete regime vectors were identical between runs of each suite. Times include the full test shell. Runtime ratios use the stricter internal limit.

| Control | Failed regimes | Wall seconds | Pooled preserve | Repair | Order | Survival | Withdrawal | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | — | 560.213 | — | — | — | — | — | 0.0 |
| strong_competent_baseline | 6/6 | 45.464 | 0.0854776 | 0.2292451 | 0.1635536 | 0.0198244 | 0.0434766 | 0.0 |
| decoupled_or_static | 6/6 | 48.033 | 0.3922335 | 0.7207071 | 0.3200958 | 0.0753909 | 0.1639575 | 0.0 |
| standalone_bypass | 6/6 | 57.041 | 0.3023554 | 0.5040528 | 0.3163041 | 0.0711848 | 0.1182978 | 0.0 |
| standalone_predictor | — | 9.613 | — | — | — | — | — | 0.0 |
| nop | — | 8.225 | — | — | — | — | — | 0.0 |

The standalone Cox predictor has no integration hooks. Nop raises the starter exception. Neither reaches numerical scoring.

The archived winner reached the verifier time guard after 5 recorded accuracy failures. The guard emits a fallback zero. Raw per-regime failures are preserved in the Docker log. No pooled result is inferred from this partial run.

## Reproduction and handoff

Build the task environment with the exact Round 1 tag. From a-controls use `./run oracle dev1` and `./run oracle fresh1 "$PWD/validation"`, then repeat with run labels dev2 and fresh2. Use `./run NAME` for each control. The runner supplies CPU, thread, network, memory and removal flags. The related smoke and independent mathematical checks use `./spot`.

The final logs and full-precision JSON are under a-controls/logs. The private audit script checks the public hashes, the one-line seed change, deterministic metrics, pooled and worst-regime margins, runtime and all control failures. Development-only logs are separate under pilots. The private solution and tests are hashed in logs/package.sha256. The public eight-file manifest is in PUBLIC-HANDOFF.md. The prior independent B and C reports describe Round 0 only. Round 1 awaits independent Role B evaluation.
