# Role A · Round 1 · Unindexed spatial multiome

## What changed

I read the prior Role B report before editing. Its 176-check evaluation and the previous B/C decisions describe Round 0. The active task keeps the frozen instrument, real tensor operators, CPU stack, input keys, field and panel dimensions, smoke fixture and three-array return type. The private generator, verifier, solution, instructions and contract now cover missing field identifiers.

Round 0 assumed a row named the same tissue field across all four acquisitions. The winning method could jointly register three poses per row, tune depth and feature gains, refine spatial estimates and handle isolated cells without reasoning about other rows. In Round 1 a strip retains four indexed chromatin images and three unindexed RNA stacks. The three file orders are independently permuted. Every field must be consumed exactly once per cycle. A displacement of zero retains the old interpretation and keeps all original outputs admissible. A false match can now take a useful image away from a different field.

The latent tissue extends past all four crops. Cell size affects all observations. Independent local transcriptional activity couples only RNA depths, with variability drifting between strips. One RNA cycle per strip suffers reduced reagent delivery. This obscures the identity of the field with weak signal, even when two other RNA images agree. Spatial dropout, ambient mixing, feature gains, skewed populations, anisotropy and isolated cells vary across the 12 regimes. The six losses separately test field identity, complete registration, sparse state inference, held-out pseudobulk recovery and the two sides of the edge decision. Registration includes field identity because a correct transform on the wrong tissue cannot give a valid registration. Concentrating state mass on smooth domains improves some sparse estimates but can erase islands or bias the held-out mixture.

The private solution computes calibrated count evidence and local depth residuals, then scores all possible within-strip pairs. It integrates each relative-pose likelihood against both anchor pose distributions. It uses this evidence to optimize all three field permutations together, before evaluating the joint pose distribution and spatial state and edge estimates. The implementation sees only the public tensors and counts. There is no training set or fitted checkpoint.

## Grounding and replay

The local upstream checkout is at `599887a616e3d9e1d53b728fc4099f7187271c6f`. See PROVENANCE.md for the source mapping and UPSTREAM-LICENSE for the matching notice. The frozen Python sources are byte-identical to the archived starter. Apart from a header and one comment, layers.py matches the upstream file. The frozen evaluation path includes distance expansion, ordered self-attention, both directions of cross-attention twice, and the count head. Docker trace and geometry tests are in `r1-evidence/audit-release.log`. Spatial acquisition, lost metadata and nuisance processes are benchmark extensions. The reduced synthetic atlas supports no clinical inference or claim of replicating a trained model.

The winning workspace was recovered from the trial's recorded successful writes. See `a-controls/r0_winner/README.md` for replay and `r1-evidence/replay-check.txt` for digests. Against the archived tests, the recovered files earned 1.0 with all 176 checks and matched the original 60 regime scores and ten aggregate scores exactly. The same files ran unmodified on the hardened task.

## Frozen evaluation

The developer seed is 3089393. The initial validation base 78585270 was drawn after freezing the files recorded in `r1-evidence/frozen.sha256`. Each suite evaluates 12 regimes, eight new panels per regime, 15,360 fields, 552,960 anchor cells and 46,080 RNA links and poses. Validation changes only the base seed in a temporary grader copy. The initial validation had a narrow worst-regime link margin. Four additional independent bases were specified together in `validate_seeds` at fixed increments of 1,000,003 to measure sensitivity. No thresholds changed for these runs. All nine Docker runs passed 190/190 checks. Dev, initial validation and the first additional seed were each run twice. Repeats agree exactly on all 72 regime values, six pooled values and six maxima. Prediction repeatability is checked separately inside the verifier.

Headroom uses 100 × (1 − loss / ceiling). The worst lock takes the maximum across regimes separately for each loss. All six seeds met the 15–24% target for each pooled metric. The developer suite and two of five unseen seeds (79585273 and 81585279) met it for every worst-regime metric as well. Three other seeds had narrower worst-regime margins. The smallest was 0.91% on field identity at high ambient contamination. The largest headroom observed across all seeds was 23.51%. No run exceeded 28%. The table compares the two fully repeated suites that achieved the target with a combined range of **15.12% to 22.63%**. The following table includes every seed.

| Loss | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Link error | pooled | 0.1013 | 0.0859809 | 15.12% | 0.0789714 | 22.04% |
| Link error | max_regime | 0.159 | 0.1346354 | 15.32% | 0.1260417 | 20.73% |
| Frame error | pooled | 0.39 | 0.3155382 | 19.09% | 0.3102865 | 20.44% |
| Frame error | max_regime | 0.498 | 0.4083333 | 18.01% | 0.4182292 | 16.02% |
| Sparse state | pooled | 0.734 | 0.5886707 | 19.80% | 0.5905212 | 19.55% |
| Sparse state | max_regime | 0.815 | 0.6629606 | 18.66% | 0.6722681 | 17.51% |
| Held-out RMS | pooled | 1.405 | 1.1290822 | 19.64% | 1.1300801 | 19.57% |
| Held-out RMS | max_regime | 1.68 | 1.3456399 | 19.90% | 1.3317701 | 20.73% |
| Boundary miss | pooled | 0.168 | 0.1343142 | 20.05% | 0.1332846 | 20.66% |
| Boundary miss | max_regime | 0.194 | 0.1500889 | 22.63% | 0.1535601 | 20.85% |
| False boundary | pooled | 0.251 | 0.2016026 | 19.68% | 0.2024431 | 19.35% |
| False boundary | max_regime | 0.287 | 0.2347001 | 18.22% | 0.2388214 | 16.79% |

### Variation across independent suites

The margin target does **not** hold uniformly over every random panel draw. For the measured link maxima, 15% headroom at loss 0.15755 requires a ceiling of at least 0.18535. Keeping headroom at most 24% at loss 0.12422 requires a ceiling no greater than 0.16345. Changing that constant alone cannot meet both. The task retains a single ceiling for every regime. The table below gives each lock’s actual headroom in percent. Each entry uses the original grader aggregation over all 96 batches for that seed. No failing regime or seed is omitted.

| Base seed | Link pool | Link max | Frame pool | Frame max | Sparse pool | Sparse max | RMS pool | RMS max | Miss pool | Miss max | False pool | False max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3089393 | 15.12 | 15.32 | 19.09 | 18.01 | 19.80 | 18.66 | 19.64 | 19.90 | 20.05 | 22.63 | 19.68 | 18.22 |
| 78585270 | 15.79 | 0.91 | 18.15 | 10.95 | 18.53 | 14.17 | 18.17 | 14.52 | 19.47 | 23.51 | 18.29 | 12.71 |
| 79585273 | 22.04 | 20.73 | 20.44 | 16.02 | 19.55 | 17.51 | 19.57 | 20.73 | 20.66 | 20.85 | 19.35 | 16.79 |
| 80585276 | 17.22 | 14.01 | 17.31 | 16.18 | 19.27 | 20.15 | 19.02 | 18.24 | 19.10 | 20.41 | 18.99 | 19.15 |
| 81585279 | 18.79 | 21.88 | 18.48 | 17.38 | 19.75 | 19.75 | 19.65 | 22.75 | 19.03 | 20.97 | 19.70 | 19.41 |
| 82585282 | 21.51 | 7.13 | 18.78 | 9.01 | 19.91 | 15.23 | 19.04 | 18.76 | 19.83 | 22.72 | 19.85 | 15.11 |

The slowest oracle run took 97.351 s against 600 s (**6.16×**). Largest peak RSS was 670.45 MiB against 3,072 MiB. Timings are internal grader times and exclude Docker startup and Python package import.

| Docker log stem | Checks passed | Reward | Time (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| dev_release1 | 190 | 1.0 | 75.575 | 665.57 |
| dev_release2 | 190 | 1.0 | 97.351 | 668.95 |
| validation1 | 190 | 1.0 | 83.049 | 667.15 |
| validation2 | 190 | 1.0 | 89.935 | 667.85 |
| replicate1 | 190 | 1.0 | 74.909 | 668.61 |
| replicate1_repeat | 190 | 1.0 | 80.454 | 667.7 |
| replicate2 | 190 | 1.0 | 76.45 | 670.45 |
| replicate3 | 190 | 1.0 | 69.301 | 668.48 |
| replicate4 | 190 | 1.0 | 57.386 | 667.05 |

## Controls on the frozen developer suite

Every scored control passed the integrity probes and every batch invariant. For these controls only per-regime numerical ceiling failures count in the regime column. The last two fail the live instrument probe before scoring. The values below are pooled losses.

| Control | Reward | Regimes failed | Link | Frame | Sparse | RMS | Miss | False | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 12 | 0.74918 | 0.87086 | 0.98447 | 2.08026 | 0.16778 | 0.34210 | 498.773 |
| strong_competent_baseline | 0.0 | 9 | 0.17860 | 0.40334 | 0.62927 | 1.21467 | 0.14217 | 0.21127 | 90.699 |
| pairwise | 0.0 | 0 | 0.10356 | 0.33351 | 0.59696 | 1.14902 | 0.13729 | 0.20243 | 75.332 |
| decoupled_or_static | 0.0 | 12 | 0.37654 | 0.76840 | 1.00055 | 1.77774 | 0.02118 | 0.72478 | 46.954 |
| standalone_bypass | 0.0 | — | — | — | — | — | — | — | 0.426 |
| nop | 0.0 | — | — | — | — | — | — | — | 0.225 |

The independent assignment baseline exceeded regime ceilings in R02, R03, R04, R05, R06, R07, R09, R11, R12.

* The recovered winner assumes identity correspondence and performs its original gain, spatial and joint pose inference.
* The strong baseline uses the same gain correction, depth residuals, pose search and edge estimation as the oracle. It optimizes each cycle's bijection exactly with pose-marginalized anchor evidence, then jointly registers all assigned scans.
* The additional pairwise solution optimizes a joint permutation using all six view pairs with independently integrated relative poses. It is close to the pooled link cutoff and represents a competitive alternative.
* The decoupled baseline matches pseudobulk compositions by linear assignment, registers each scan separately and computes edges from independent posterior marginals.
* The bypass runs the full reference inference using a separate newly constructed model. It fails the exact-instance forward check. The untouched starter raises its original exception.

## Calibration and reproducibility

The initial pilot used 112 fields and stronger shared depth. The developer runs for the final 160-field assay used bases 3089393 and 6457091. The first validation (85708475) earned 1.0 but showed worst held-out and miss margins below 15%. Their ceilings moved from 1.645 and 0.189 to 1.680 and 0.194. A second run (35849084) also passed, with 27.61% pooled and 25.21% worst link headroom. The pairwise variant was within 0.00045 of the original pooled link ceiling. Link ceilings moved from 0.104 and 0.164 to 0.102 and 0.159. Validation base 59566715 passed with pooled link and frame margins of 24.49% and 24.23%. The final pooled limits are 0.1013 and 0.390 to keep both developer and calibration errors within the requested margin range for this adjustment. These earlier runs are calibration evidence. Generator and oracle remained unchanged across the limit revisions. The additional validation rows quantify finite-sample variation on independent panels.

Run `./run build` and `./confirm` in the authoring directory to reproduce the frozen suite. The wrapper runs offline with the requested image tag on ARM64, two CPUs, four 2-thread caps, a 4 GiB container and automatic removal. The 3 GiB peak RSS check covers the in-process grader. Each control installs its own implementation in an ephemeral workspace. The development control path executes the packaged tests/test.sh. The in-process source, hook, sensitivity and immutability checks enforce ordinary integration. They are not a general sandbox against malicious code.

The 11-file task passed the identity-pattern scan. The public handoff provides only file hashes and scope. The sole smoke example checks one tiny input. No private distributions, references or control scripts are copied into the build context. Role B can independently assess the published interface and thresholds.
