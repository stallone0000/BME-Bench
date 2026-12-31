# Round 0 engineering report

## Fit and implementation

The pinned source contains operational metric and collection code. The monitoring boundary is downstream of image encoders. The benchmark replaces the unavailable hospital stream with a fixed projection phantom and does not require clinical data, pretrained models, a cloud backend or a GPU. PROVENANCE.md identifies the source sections and changes. These are simulated audits, with no validation for clinical use.

Each run covers 12 independent network calibrations and 82,944 ward-days. The generator traces finite chords through lung regions, integrates transmission, models AP magnification and exposure-dependent noise and produces five fixed appearance descriptors and three correlated finding heads. It varies case mix, detector response, score calibration and study linkage. It can break joint alignment while preserving the entire score marginal. Two unobserved shared worklists, local arrivals, concurrent changes, ramps, weekend troughs and gaps create a spatial and temporal inference problem. The simulation is a compact analytic projection model. It does not simulate a full radiograph or a trained encoder.

The service drives the upstream tabular registration, preparation, column extraction and prediction path at every tick. Only the two extension tails can change among supplied Python sources. The verifier checks the rest against tests/manifest. It runs the candidate in a separate interpreter and waits for all ward outputs before writing the next daily block. The parent calculates the paired-reference statistics, category and projected transport effects, grouped standardized drift and rank-based endpoints. It never imports the candidate extensions. Commissioning and verification consume real upstream code. An unregistered implementation has no entry point. As usual for root in a shared container, these integrity checks assume the agent respects the isolation rules.

The reference fits view-conditioned joint likelihoods, shares estimates where acquisition or scoring mechanisms coincide, infers the balanced workload partitions over time, tracks a distribution over persistent and abruptly changing mixtures and propagates its uncertainty through the ranking endpoint. A common point estimate drives the mixture, response, effect and performance scores. Uncertainty has a separate cost and must cover the performance implied by that estimate. The public specification supplies all scoring definitions, including ties, day 0 and overlap handling. The only smoke checks shapes and ranges.

## Final Docker evidence

Built with the specified dev tag from the authorized ARM64 CPU image. The network was disabled. All runs had two CPUs, the four thread settings at two and a 3 GiB memory and swap limit. Harbor 0.28.0 parsed task.toml. Verification used direct ephemeral Docker runs. The 600 s timeout is a guard only. The command sequence is in run.sh. Use dev1 dev2 unseen1 unseen2 blind1 blind2 and the four control names as arguments after rebuilding. The private stress driver calls the same verifier with a different root seed. Raw full-precision metrics are in results/. Pilot logs in pilots/ predate the final gates.

Development seed 733109 and independent seeds 98162543 and 14782361 regenerate all panels, assignments, schedules, exposures, noise and studies. Inference was fixed before both independent draws. The first two suites informed initial grading calibration. The third passed those gates but showed excess sensitivity to the small response set in one high-volume network (4.16% margin). We retained all pooled thresholds, combined sustained and response errors in the local response budget and increased the low-volume M ceiling from 0.063 to 0.064. All three suites were rerun after that change. The independent seeds were unseen by the solver design but informed final threshold calibration. Each suite gave identical per-network and pooled metrics on consecutive repeats. No blind frontier-agent trial was run.

| Run | Reward | Verify seconds | Timeout factor | Peak MiB from cgroup |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 22.693 | 26.4× | 486.9 |
| dev2 | 1.0 | 22.424 | 26.8× | 489.9 |
| unseen1 | 1.0 | 19.821 | 30.3× | 477.8 |
| unseen2 | 1.0 | 19.691 | 30.5× | 478.2 |
| blind1 | 1.0 | 24.201 | 24.8× | 483.5 |
| blind2 | 1.0 | 25.271 | 23.7× | 484.5 |
| nop | 0.0 | 10.944 | 54.8× | 417.3 |
| standalone_bypass | 0.0 | 9.269 | 64.7× | 418.0 |
| decoupled_or_static | 0.0 | 14.001 | 42.9× | 458.9 |
| strong_competent_baseline | 0.0 | 19.032 | 31.5× | 460.7 |

## Oracle margins

M measures pathway error, R response error, D grouped drift error, A finding AUROC error and I the mean interval score. Headroom is 100 × (1 − value / ceiling). For the network locks the value is the largest fraction of the applicable ceiling used by any of the twelve networks. The two volume bands are specified in CONTRACT.md. Discrete gates require all records, simplex validity, interval order, audit coherence and source integrity. All three suites passed every discrete gate without an exception. Independent endpoint checks on seven pure and six mixed panels agreed with weighted SciPy and scikit-learn evaluations within 1e-10.

| Axis | Ceiling | Dev | Margin | Independent 1 | Margin | Independent 2 | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| pool M | 0.0535 | 0.04326376 | 19.13% | 0.04351098 | 18.67% | 0.04395003 | 17.85% |
| pool R | 0.0775 | 0.06262272 | 19.20% | 0.06304774 | 18.65% | 0.06574848 | 15.16% |
| pool D | 0.67 | 0.54162195 | 19.16% | 0.54654598 | 18.43% | 0.53514258 | 20.13% |
| pool A | 0.01445 | 0.01130839 | 21.74% | 0.01217447 | 15.75% | 0.01168826 | 19.11% |
| pool I | 0.0367 | 0.02911707 | 20.66% | 0.03019749 | 17.72% | 0.02988880 | 18.56% |
| worst fraction M | 1 | 0.80795561 | 19.20% | 0.81828510 | 18.17% | 0.84392494 | 15.61% |
| worst fraction M+R | 1 | 0.77204810 | 22.80% | 0.77183791 | 22.82% | 0.84604971 | 15.40% |
| worst fraction D | 1 | 0.84464670 | 15.54% | 0.80764868 | 19.24% | 0.78556450 | 21.44% |
| worst fraction A+2I | 1 | 0.76368532 | 23.63% | 0.84190268 | 15.81% | 0.80307104 | 19.69% |
| worst fraction I | 1 | 0.78063163 | 21.94% | 0.83967633 | 16.03% | 0.80102224 | 19.90% |

## Controls

The bypass adds an independent constrained mean-matching module without registering it. The daily control fits a regularized mixture by iterative likelihood maximization without temporal or spatial state. The strong control gets the same joint evidence as the reference, uses two 18-step empirical Bayes mixture fits per tick, likelihood-ratio forgetting with peer evidence, balanced clustering of ward histories, local shrinkage and concentration-adjusted posterior intervals. The daily and strong implementations both use the commissioning performance endpoint. The strong baseline was competitive on interval scoring. On the earlier independent ward design a tuned baseline came too close to the reference, so shared worklists were added to the simulator and clustering to both estimators.

| Control | M | R | D | A | I | Reward | Networks failing ≥2 axes |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.25562456 | 0.27552291 | 3.50896386 | 0.07848287 | 1.00000000 | 0.0 | 12 |
| standalone_bypass | 0.25562456 | 0.27552291 | 3.50896386 | 0.07848287 | 1.00000000 | 0.0 | 12 |
| decoupled_or_static | 0.10187442 | 0.09828256 | 1.24383409 | 0.02560323 | 0.09779439 | 0.0 | 12 |
| strong_competent_baseline | 0.06179400 | 0.08266305 | 0.79760826 | 0.01351703 | 0.03101406 | 0.0 | 6 |

| Network | Dominant stress | Strong control network failures |
|---|---|---|
| 0 | portable overload | M, D |
| 1 | mixed fluid and focal surge | M, M+R, D |
| 2 | emergency intake | M |
| 3 | mobile underexposure | none |
| 4 | linkage failure during surge | none |
| 5 | score rollout | none |
| 6 | intermittent remote feed | M, M+R |
| 7 | detector and linkage | none |
| 8 | opacity and calibration | M, M+R |
| 9 | congestion and mismatch | M, M+R, D |
| 10 | score-only failures | none |
| 11 | exposure and fluid | M, M+R |
