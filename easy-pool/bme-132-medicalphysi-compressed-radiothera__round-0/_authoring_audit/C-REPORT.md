# Role C independent audit · round 0 after B1 repair

**ready_for_luna · 96/100 · zero open defects**  
Task `bme-132-medicalphysi-compressed-radiothera`

## Native Harbor evidence

I inspected both saved jobs under `synth/b-verify-jobs/<task-id>-{oracle,nop}`. Both locks and the installed CLI identify Harbor 0.28.0. Each job has one trial and empty exception statistics. Agent identity, verifier/reward.txt, trial result.json reward and job mean agree. Both trial exception_info values are null. All eight frozen test hashes match. No Harbor rerun was needed.

| Agent | Trial suffix | Reward | Complete | Pass / fail | Peak sampled RSS in bytes |
|---|---|---:|---|---|---:|
| oracle | KkpGEV2 | 1.0 | true | 12 / 0 | 377470976 |
| nop | hXQZyqN | 0.0 | true | 0 / 12 | 276287488 |

**B1 closed.** Both verifier/results.json files contain two measured cases in each of six families. Every oracle row has six metrics. Every nop row records zero dose, failed fluence and target checks and five defined metrics. A zero reference norm makes relative plan discrepancy undefined. The verifier omits that ratio and continues through case 11. No incomplete rows remain.

## Source and real-system checks

1. The seed's 2025 publication year and DOI 10.1002/mp.17736 agree with the [journal record](https://pubmed.ncbi.nlm.nih.gov/40056137/). The local full text is the earlier preprint. The resolved PDF parses as 25 pages and fresh pdftotext output matches all 49,297 characters of paper.txt. The paper names the [official repository](https://github.com/PortPy-Project/CompressRTP), matching the seed and clean checkout origin. HEAD equals `867ff1632026b9d25ae9ea84ca2a5612b2a076a9`.
2. PROVENANCE.md maps §2.1 Algorithm 1 to compress_rtp/utils/get_sparse_plus_low_rank.py lines 10–29 and §2.2 Problem 2 to compress_rtp/compress_rtp_optimization.py lines 41–158. I compared the strict primary threshold, seeded residual SVD, lifted dose and structure penalties with both adaptations. The public prefixes match the frozen copies byte for byte. The verifier calls the split, retains CSR support and evaluates the lifted dose with Wx assigned from the submitted fluence. It independently recomputes full dose.
3. The synthetic voxel and beamlet geometry drives primary spread, scatter and depth attenuation. Calibration must preserve forward and adjoint responses while a separate planner handles fractionation, organ constraints and smoothness. The oracle jointly refines sparse values and low-rank factors and solves constrained fluence problems. A single convex plan cannot certify the calibration. The contract specifies measurements without giving a calibration recipe. The solution installs only its own extensions and never reads /tests.
4. The authorized physics-robotics ARM64 image has default root, CPU only, with no GPU compose requirement. Fixed seeds, single-thread libraries and local dependencies support deterministic offline execution. B's control runner uses disabled networking and a 3 GiB cap. Harbor declares 4096 MB for the container. The 3 GiB working budget is monitored by aggregate RSS every 100 ms, which can miss short peaks. Both measured runs are well inside budget. No timing score applies. The synthetic physics and sampled memory evidence limit the scope of this assessment.

## Anonymity

I scanned the full task tree for the specified usernames, host, group, paths and mirror strings and reviewed the instruction and environment including license and source comments for title, author, venue, article identifiers and repository links. No matches or identifying attribution surfaced. There is no task-root README. The metadata author is BME-Bench and there is no verifier.environment table.

## Fairness and ground truth

The public instructions and contract cover immutable boundaries, process separation, return types, dimensions, finite values, storage order, signs, bounds, units, coordinates, all hard checks and all six pooled and worst ceilings. I checked worker.py, verify.py and metrics.py against these requirements.

- **Dose and coverage.** Both dose paths divide by R/F. Course maxima and cc-weighted organ means divide by R and allow 1e-7. The target floor is inclusive at 0.75. Ten times the count at or above 0.90 must reach nine times the target count.
- **Response banks.** Field profiles follow C-order local grids with independent column normalization. Sensitivity uses all four regions, cc-weighted centroids and normalized volume and moment columns. The error acts by transpose on this bank.
- **Burden.** Differences of x/u run along axes 2 and 1 separately without crossing fields. Their means receive weights 0.6 and 0.4 and a factor of two inside the square root alongside unweighted regional second moments.

I recomputed the arithmetic mean and maximum from the twelve oracle rows. Margins below are percentages of the corresponding public ceilings remaining. All exceed 15%.

| Metric | Mean | Maximum | Mean margin | Worst margin |
|---|---:|---:|---:|---:|
| Kernel | 0.02496843 | 0.02809758 | 31.97% | 27.02% |
| Fields | 0.00269741 | 0.00339033 | 75.02% | 72.21% |
| Sensitivity | 0.00156061 | 0.00221162 | 55.54% | 45.39% |
| Discrepancy | 0.00014378 | 0.00023129 | 73.52% | 62.82% |
| Target | 0.01474143 | 0.01703467 | 68.37% | 73.79% |
| Burden | 0.31360205 | 0.33798694 | 21.99% | 22.83% |

## Shortcut controls

The standalone replacement earned 0.0 at the immutable optimization prefix check before execution. Separately, b-controls/strong.py uses twelve masked SVD updates, constrained CLARABEL planning and plan correction. Its log shows 0.0 across lateral, superior, oblique, thin-target, volume-shift and wide-field pairs. Even its best sensitivity error was 0.00655262 against a worst-case ceiling of 0.00405. Thus every case fails independently of pooling. Round 0 has no previous winner to replay.
