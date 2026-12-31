# Role A engineering report

## Scope and grounding

The selected execution path is the paper’s supervised ECG backbone and its frozen-feature evaluation protocol. PROVENANCE.md identifies the source, citation, equations and implementation boundaries. We extend this path to paired acquisition-shift inference on 100 Hz vectorcardiographic phantoms. The source benchmark includes standardized regression of ECG features and identifies distribution shift as a limitation. This is a new recovery task evaluated through that real system, with synthetic targets. It makes no diagnostic claims and does not reproduce the eight-model leaderboard.

Each record contains a subject-specific lead field, calibrated limb identities, six chest projections, a beat trigger stream and 10 s of noisy incomplete ECG. Independent atrial, QRS, ST and repolarization vectors interact with respiratory modulation, variable cycle lengths, different morphologies, baseline motion, spatially coherent and independent noise, sparse electrode disturbances and overlapping erasures. The clean signal, offset and beat subtypes are withheld. Every regime has 96 records. Regime numbers below are zero-based.

The reference modifies VectorTransform.estimate in the vendored transform stack and TimeSeriesDataset.reconstruct in the dataset. It estimates a robust spatial source from partial observations and uses a common morphology basis, correlated beat innovations and a low-frequency displacement model. A banded Gaussian solve marginalizes beat variability before estimating displacement. The dataset then revisits observed electrode residuals with phase-dependent confidence for the final dipole. The lead projection enforces exact montage geometry even during complete gaps. Alternatives that simply smooth or align cycles risk suppressing irregular complexes and biasing downstream intervals.

## Trusted execution

The scorer checks immutable hashes, restores pristine method tails in its own copy and runs the submission in a different Python interpreter with only the installed task modules on the task import path. Numeric pipes pass one observation at a time. Original latent arrays stay in the parent. The grader recomputes the restored ECG and infers predictions on both members of each pair. Neither labels nor scores are accepted from the submission. This separation protects scoring from accidental module changes. It is not a hostile-code security sandbox.

The upstream Compose and Transform call the solver. FixedCrop, four residual S4 blocks, the projected query head and TimeSeriesDataset.aggregate_predictions run on both clean and restored signals. The measurement loss is mandatory. See evidence/kernel.log for a traced two-record batch, the 8,808 frozen parameters and numerical agreement of the CPU conjugate sum with a separately evaluated paired rational form (maximum absolute difference 1.59e-14 in complex128). The model uses state size eight, width 24 and no dropout at inference. The source crop endpoint assertion was repaired for the final half-open interval. CPU einsum and explicit conjugate pairs replace optional accelerator and training dependencies.

Private train.py performed a fixed one-time fit on 1,856 independent clean phantoms with 192 validation records, seed 1702 for waveforms and 151 for Torch. Targets are standardized nominal cycle length, depolarization width, QT and two frontal angles. The final checkpoint was fixed at update 900. Validation MAEs in train.log are about 0.128, 0.117, 0.105, 0.034 and 0.032 standardized units. No fitting occurs in the image or verifier. No external weights or patient data were used.

## Calibration and replay

Headroom equals 100 × (limit − error) / limit. All loss columns use mV except dimensionless prediction drift. Worst means the maximum of the twelve regime means for each individual loss. The two extra rows are maxima over records. The component range check is a validity condition. Projection, finite shape, fixed-code checks and all record-level invariants passed on both suites, with zero violations. Binary checks have no continuous margin.

The reference and pooled thresholds were frozen before drawing the independent seed. Dev uses 7021351 and fresh uses 98520606753915, with exactly the same generator and a separate RNG stream per regime. After the first held-out check, only the worst displacement and repolarization ceilings and the displacement slew cap were tightened (0.0126 to 0.0123, 0.0200 to 0.0197 and 0.036 to 0.0345). No reference or waveform changes followed. The held-out seed therefore tests algorithm generalization and informed the final cap audit. The final verifier differs from fresh.py by the seed alone.

| Gate | Limit | Dev | Margin | Fresh | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| pooled Displacement | 0.00960 | 0.00773329 | 19.44% | 0.00770848 | 19.70% |
| pooled Complex | 0.02050 | 0.01647647 | 19.63% | 0.01642648 | 19.87% |
| pooled Repolarization | 0.01630 | 0.01310804 | 19.58% | 0.01309532 | 19.66% |
| pooled Gaps | 0.01400 | 0.01128185 | 19.42% | 0.01129744 | 19.30% |
| pooled Measurement drift | 0.05350 | 0.04258218 | 20.41% | 0.04188786 | 21.70% |
| worst Displacement | 0.01230 | 0.01000278 | 18.68% | 0.00947218 | 22.99% |
| worst Complex | 0.02500 | 0.02002167 | 19.91% | 0.01962610 | 21.50% |
| worst Repolarization | 0.01970 | 0.01606194 | 18.47% | 0.01512249 | 23.24% |
| worst Gaps | 0.01800 | 0.01434790 | 20.29% | 0.01392582 | 22.63% |
| worst Measurement drift | 0.07600 | 0.05985591 | 21.24% | 0.06335462 | 16.64% |
| hard Slew | 0.03450 | 0.02671058 | 22.58% | 0.02857533 | 17.17% |
| hard Median residual | 0.06300 | 0.05051198 | 19.82% | 0.04900384 | 22.22% |

## Final Docker evidence

Built environment/ as `bmebench-a-bme-290-iclr-benchmarking-ecg-fms-a-realit:dev` on the authorized ARM64 base. CPU-only execution, network disabled, two cores, four thread variables set to 2 and a 2800 MiB cgroup ceiling with no additional swap. Peak is memory.peak for the entire container. Zero GPU allocation. The standard 600 s timeout was retained. All twelve vectors, both summary vectors and the safety maxima match exactly across each pair of consecutive runs. Evidence files include unrounded metrics. Harbor 0.28.0 parsed the task configuration. The manual tests ran in Docker. No frontier-model trial was run.

| Replay | Reward | Grader seconds | Peak MiB | Timeout factor |
| --- | ---: | ---: | ---: | ---: |
| dev-1 | 1.0 | 33.23 | 463.7 | 18.1× |
| dev-2 | 1.0 | 32.19 | 462.9 | 18.6× |
| fresh-1 | 1.0 | 34.65 | 463.6 | 17.3× |
| fresh-2 | 1.0 | 37.79 | 464.5 | 15.9× |

## Negative controls

| Control | Reward | Failure |
| --- | ---: | --- |
| nop | 0.0 | Untouched VectorTransform raises NotImplementedError |
| standalone_bypass | 0.0 | Independent interpolation, pseudoinverse and filtering module installed outside both hooks. Original transform still raises NotImplementedError |
| decoupled_or_static | 0.0 | Masked ridge reconstruction, fixed zero-phase drift and low-pass filters. All five pooled limits fail |
| strong_competent_baseline | 0.0 | All five pooled limits fail despite passing both record-level constraints |

The strong control combines six spatial reweighting passes using lead-specific scales, robust TP and PR regression on a damped cosine basis, phase-dependent filtering, impulse suppression and noise-adaptive empirical beat shrinkage. Its observed measurement drift and gap errors reflect the tradeoff between smoothing and waveform preservation. It uses the full input and both hooks with the same scoring code.

| Control and reduction | Displacement | Complex | Repolarization | Gap | Measurement |
| --- | ---: | ---: | ---: | ---: | ---: |
| decoupled_or_static pooled | 0.0513385 | 0.0658513 | 0.0643009 | 0.0661381 | 0.3335104 |
| decoupled_or_static worst | 0.0632130 | 0.0787909 | 0.0757961 | 0.0790928 | 0.4859906 |
| strong_competent_baseline pooled | 0.0125861 | 0.0231971 | 0.0163911 | 0.0179075 | 0.1097027 |
| strong_competent_baseline worst | 0.0166435 | 0.0287245 | 0.0206219 | 0.0249339 | 0.1544966 |

| Regime | Strong displacement | Complex | Repolarization | Gap | Measurement | Worst caps exceeded |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 Mixed noise | 0.0111539 | 0.0205914 | 0.0138139 | 0.0154594 | 0.1186254 | Measurement drift |
| 1 Fast rhythm | 0.0144720 | 0.0216438 | 0.0165116 | 0.0192042 | 0.0875272 | Displacement, Gaps, Measurement drift |
| 2 Slow rhythm | 0.0106797 | 0.0221167 | 0.0154570 | 0.0175903 | 0.1544966 | Measurement drift |
| 3 Broad complexes | 0.0109127 | 0.0235674 | 0.0151017 | 0.0162560 | 0.0617002 | None |
| 4 Frequent atypical beats | 0.0110385 | 0.0245961 | 0.0158798 | 0.0175967 | 0.1207682 | Measurement drift |
| 5 Raised ST | 0.0107797 | 0.0206507 | 0.0135378 | 0.0148657 | 0.0710635 | None |
| 6 T alternation | 0.0109018 | 0.0204848 | 0.0146572 | 0.0145486 | 0.1027878 | Measurement drift |
| 7 Large wander | 0.0131725 | 0.0211833 | 0.0173653 | 0.0150044 | 0.1196344 | Displacement, Measurement drift |
| 8 High noise floor | 0.0141228 | 0.0247793 | 0.0173794 | 0.0189504 | 0.1198263 | Displacement, Gaps, Measurement drift |
| 9 Electrode pops | 0.0129370 | 0.0229440 | 0.0162960 | 0.0174047 | 0.1054557 | Displacement, Measurement drift |
| 10 Overlapping gaps | 0.0142198 | 0.0270829 | 0.0200720 | 0.0249339 | 0.1498264 | Displacement, Complex, Repolarization, Gaps, Measurement drift |
| 11 Combined faults | 0.0166435 | 0.0287245 | 0.0206219 | 0.0230753 | 0.1047209 | Displacement, Complex, Repolarization, Gaps, Measurement drift |

The strong control exceeds at least two simultaneous regime limits in 6 regimes. The status field counts these regimes only. Public smoke passed after installing the reference. The BME release checks found zero anonymity or archive leaks across the full task. The underlying NetBench scanner flagged its own author schema twice, which the BME audit explicitly excludes while requiring the anonymous BME-Bench author. All public file digests are in PUBLIC-HANDOFF.md.

To replay from the repository root, use the private run.sh with argument build, then oracle dev or oracle fresh, or the name of any control. The runner launches an ephemeral container per invocation. The final dev image is disposable.
