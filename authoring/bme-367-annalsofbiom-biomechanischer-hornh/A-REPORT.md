# Round 0 engineering report

## What runs

The task reconstructs two pressure-coupled viscoelastic contributions in corneal replicas. Each of 12 anatomy and acquisition settings has 768 independent replicas, four measured pressure histories of 192 points and a fifth unseen standardized ramp and hold. There are 9,216 recovery problems and 7,077,888 scheduled depth samples per suite, including missing observations. No clinical data, weights or network services are involved. The seed's supplied publication is a methods manual. See PROVENANCE.md for the venue discrepancy, rights notice and limitations.

The immutable Go main constructs a 9 × 20 polar shell with 181 nodes and 340 faces, through-thickness material integration, focal weakening or swelling where configured, and prestress at the imaged geometry. The module extension receives that shell directly. Newton equilibrium with pressure normal to the deformed faces and bending at internal edges determines the field. The probe reads the mean membrane tension over each local patch. This modulates the slow component, while the fast component responds locally. The two contributions share the same depth history.

The six extracted source files passed source_check.py against the pinned tree after specified trimming, comment removal, whitespace normalization and import anonymization. The immutable snapshot digest is checked at verification. Only sim/ni.go and submitted Go or Python siblings in sim are taken from the submission, excluding types.go. The reference solution changes the indentation entry point in that upstream file, equilibrates each pressure once per batch and reuses apexTension and indentVE. The independent verifier runs its own Go shell and contact replay. Hidden depth histories come from a separate vectorized discrete contact implementation. The submitted process sees force, corrupted depth, site and shell data. No score depends on wall-clock speed within the limits.

## Inverse reference

The estimator carries the displacement, both relaxation histories and their log-parameter sensitivities through each force record. Initial short-lag contrasts reduce reset bias. The joint robust updates eliminate a free affine depth calibration and search possible persistent reset times with cumulative weighted projections, while retaining samples after a reset. Each proposed nuisance subspace also projects the sensitivity matrix. Four bounded material estimates are then used for the new pressure's independent standard test. A separate centered finite difference check at three tensions and three material states over 192 steps gave a maximum absolute sensitivity discrepancy of 1.64e-9 µm per log unit or less (derivative.log).

A preliminary 192-replica run tested feasibility. Two 384-replica pilot groups showed variation in the worst creep loss. Both are development data and were combined to stabilize the final comparison. Final development seeds are 693137 and 80734291. The independent stress seeds are 15409723 and 57110467. They refresh locations, latent properties, shifts, bursts, omissions and noise within all twelve regimes. The stress runs only override the seed tuple on a disposable copy. Each run starts from a clean image. The two repeats of each suite agree in every reported regime score and both summary vectors.

## Quantitative gates

Each percentage margin is 100 × (ceiling − observed) / ceiling. The worst column uses the largest mean across the 12 regimes for that axis. CIT uses absolute percentage points. All other axes use 100 times absolute natural log ratio. No clinical interpretation is implied.

| Gate | Axis | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Local | 3.43 | 2.750288 | 19.82% | 2.793859 | 18.55% |
| Pooled | Membrane | 0.86 | 0.690307 | 19.73% | 0.683012 | 20.58% |
| Pooled | Fast | 5.7 | 4.581154 | 19.63% | 4.633025 | 18.72% |
| Pooled | Slow | 3.67 | 2.942571 | 19.82% | 2.918965 | 20.46% |
| Pooled | EHZ | 0.472 | 0.380951 | 19.29% | 0.383712 | 18.71% |
| Pooled | CIT | 0.165 | 0.132687 | 19.58% | 0.133042 | 19.37% |
| Worst | Local | 4.02 | 3.169423 | 21.16% | 3.359310 | 16.44% |
| Worst | Membrane | 1.07 | 0.849659 | 20.59% | 0.880914 | 17.67% |
| Worst | Fast | 6.78 | 5.393903 | 20.44% | 5.522903 | 18.54% |
| Worst | Slow | 4.32 | 3.448222 | 20.18% | 3.378289 | 21.80% |
| Worst | EHZ | 0.606 | 0.482013 | 20.46% | 0.461281 | 23.88% |
| Worst | CIT | 0.225 | 0.179943 | 20.03% | 0.175916 | 21.82% |

All four reference runs returned one complete finite record per replica. Discrete gates allow zero failures. Every estimate was in the specified positive material box, all five tension checks met 1e-9 N/mm and every EHZ and CIT replay met 1e-6 absolute tolerance with EHZ strictly between 0 and 500 kPa and CIT strictly between 0 and 100%. These consistency tolerances are hard invariants.

## Independent controls

The unchanged starter and the separate executable fail the integration check. The latter compiles a complete predictor in an independent tree and leaves the designated module untouched. The static control balances the actual shell and uses fixed material values with the real pressure-dependent forward response. The competing solver uses the same correct sensitivities, three bounded starts, 24 iterations each, joint soft-L1 regression, affine nuisance elimination, local median reset detection at two scales and joint jump-amplitude refitting. It reruns detection after the fit improves and selects by robust loss. Both numerical controls pass the shape and physical replay checks. Their losses determine rejection.

| Control | Reward | Local | Membrane | Fast | Slow | EHZ | CIT | Regimes failing at least two caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — | integration |
| standalone_bypass | 0.0 | — | — | — | — | — | — | integration |
| decoupled_or_static | 0.0 | 26.79321 | 22.37736 | 32.94044 | 29.11410 | 17.06359 | 1.67375 | 12 |
| strong_competent_baseline | 0.0 | 6.80699 | 2.14064 | 10.81237 | 8.65854 | 1.21881 | 0.41099 | 12 |

### Per-regime cap violations by the competing solver

| Index | Local | Membrane | Fast | Slow | EHZ | CIT | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.10250 | 1.76709 | 8.48218 | 7.07602 | 1.06563 | 0.31328 | 6 |
| 1 | 7.21137 | 1.77753 | 11.85867 | 7.85722 | 0.91079 | 0.38276 | 6 |
| 2 | 7.44579 | 2.62905 | 10.82704 | 8.81934 | 1.60198 | 0.34465 | 6 |
| 3 | 7.43178 | 1.94206 | 11.67604 | 8.54929 | 1.08682 | 0.38655 | 6 |
| 4 | 6.17368 | 2.25837 | 10.40870 | 8.74951 | 1.17659 | 0.53848 | 6 |
| 5 | 5.79701 | 1.88759 | 8.92026 | 7.98337 | 1.14768 | 0.30581 | 6 |
| 6 | 7.13714 | 2.48957 | 11.30380 | 9.67767 | 1.42897 | 0.52360 | 6 |
| 7 | 7.57127 | 2.01703 | 12.81524 | 8.77214 | 1.10960 | 0.36301 | 6 |
| 8 | 6.27933 | 2.16572 | 9.74189 | 8.64059 | 1.00641 | 0.49917 | 6 |
| 9 | 5.93783 | 2.02779 | 9.13160 | 8.97314 | 1.25163 | 0.38023 | 6 |
| 10 | 7.35506 | 1.82912 | 11.53089 | 8.19360 | 1.16043 | 0.32947 | 6 |
| 11 | 8.24105 | 2.89679 | 13.05212 | 10.61061 | 1.67922 | 0.56489 | 6 |

## Mechanical evidence

Docker used the prescribed ARM64 development tag with two CPUs, numerical thread caps, no network, no GPU and a 3 GiB memory and swap ceiling. Timings below cover test.sh, including build and replay. Peak is whole-container cgroup memory. Raw records are the named logs. The private run script reproduces the checks after rebuilding the image. Use argument oracle for development, oracle 15409723,57110467 for stress or the control name for a control.

| Run | Reward | Seconds | Peak MiB | Verifier budget / time |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 49.098 | 124.4 | 12.22× |
| dev2 | 1.0 | 51.117 | 125.7 | 11.74× |
| fresh1 | 1.0 | 46.364 | 124.0 | 12.94× |
| fresh2 | 1.0 | 32.158 | 124.3 | 18.66× |
| nop | 0.0 | 0.338 | 17.6 | 1775.15× |
| standalone_bypass | 0.0 | 0.375 | 52.7 | 1600.00× |
| decoupled_or_static | 0.0 | 33.343 | 124.0 | 17.99× |
| strong_competent_baseline | 0.0 | 90.454 | 124.3 | 6.63× |

The public smoke passed in both starter and solved states. The full suite was exercised with Docker and the task scripts. There was no separate Harbor agent trial. Baseline rejection measures these controls only and does not establish a pass rate for a specific frontier model.
