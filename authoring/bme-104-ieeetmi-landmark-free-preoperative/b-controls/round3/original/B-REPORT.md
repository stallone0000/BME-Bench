# Round 2 independent verification

The public SHA-256 values matched the handoff. Public files contain no identified provenance or private infrastructure strings. The authorized ARM64 imaging base defaults to root. The contract and zero GPU reservation require CPU execution. This task exercises actual depth backprojection, dual softmax matching, weighted Procrustes and deformation pyramid operators in a causal mesh registration pipeline.

The independent verifier was frozen before solution inspection. See `b-controls/r2-freeze.sha256`. The previous tests were moved to private storage without reading them. No manual image build was needed.

## Workloads and enforcement

Run `views.sequence(j)` with j from 0 through 17. The seed is 385021 + j. Consecutive groups of three vary roll, spike density with descriptor decoys, exposure bias, shutter motion, relaxation under high load and tool coverage. Each anatomy has seven epochs. The generator validates observability, probe conditioning, visible support, noise bounds and reference barriers. It hides the response bed after epoch two.

The worker receives one acquisition at a time. The parent withholds future frames until it has replayed the current reply. It reconstructs both stages and history with pristine fixed code, checks signed endpoint and swept tetrahedral volumes, depth, edge ratios, normals and rendering, then computes six errors. The unprivileged worker runs from a clean root-owned copy and checks both calls and input integrity. The parent samples cgroup memory and enforces the deadline. These checks do not constitute a hardened sandbox against arbitrary malicious Python.

Each patient, regime and pool counts as one mandatory case with six simultaneous limits. An early abort fails pending cases. The contract gives each epoch equal weight within its aggregate and requires binary reward.

## Native Harbor 0.28.0

| Agent | Reward | Verify seconds | Exceptions | Peak sampled bytes |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 67.569971 | 0 | 852705280 |
| nop | 0.0 | 5.887792 | 0 | 677945344 |

The 600 s verification timeout is 8.88 times the oracle duration. The worker budget is 480 s. The sampled memory ceiling is 3,221,225,472 bytes.

## Discrimination

| Submission | Pass | Fail | Reward | Failed regimes |
|---|---:|---:|---:|---:|
| oracle | 25 | 0 | 1.0 | 0 |
| nop | 0 | 25 | 0.0 | 6 |
| bypass | 0 | 25 | 0.0 | 6 |
| static | 0 | 25 | 0.0 | 6 |
| r1_winner | 0 | 25 | 0.0 | 6 |
| strong_competent_baseline | 0 | 25 | 0.0 | 6 |
| harmonic | 25 | 0 | 1.0 | 0 |
| nan | 0 | 25 | 0.0 | 6 |
| mutate | 0 | 25 | 0.0 | 6 |
| support | 0 | 25 | 0.0 | 6 |

The standalone rigid estimator replaces engine.py. The static fit uses iteratively reweighted similarity matching with zero commands. The archived winner matches the seven hashes in r2/controls.sha256. The supplied competent baseline jointly optimizes both exposures, calibration, motion, descriptors and causal mechanics. The additional harmonic variant augments that solver with six linear sine and cosine nuisance coefficients and ridge regularization. It uses no hidden labels or fitted answer files. Additional probes submit NaN weights, change V and nominate only eleven vertices.

## Numerical comparison

Each group shows the maximum of the corresponding means. Headroom is 100 × (ceiling − oracle) / ceiling. Strain is in percent, other errors in mm. The JSON files retain full precision.

| Scope | Metric | Ceiling | Oracle | Headroom | Strong | Harmonic | Round 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pool | initial | 1.59 | 0.5936258076 | 62.665% | 0.5936347047 | 0.5936254558 | nan |
| Pool | material | 0.111 | 0.0877916692 | 20.908% | 0.2175087552 | 0.0889781305 | nan |
| Pool | bed | 0.0845 | 0.0673715458 | 20.270% | 0.1562115643 | 0.0678204748 | nan |
| Pool | lift | 0.0825 | 0.0660676356 | 19.918% | 0.0889031799 | 0.0657725035 | nan |
| Pool | strain | 0.355 | 0.2594782922 | 26.908% | 0.3129994815 | 0.2593346569 | nan |
| Pool | increment | 0.109 | 0.0843211724 | 22.641% | 0.1108748614 | 0.0842430168 | nan |
| Regime | initial | 1.657 | 0.6079671421 | 63.309% | 0.6080496325 | 0.6079653530 | nan |
| Regime | material | 0.113 | 0.0880482418 | 22.081% | 0.2331090665 | 0.0902105637 | nan |
| Regime | bed | 0.086 | 0.0675980392 | 21.398% | 0.1658140131 | 0.0680652684 | nan |
| Regime | lift | 0.084 | 0.0665083461 | 20.823% | 0.0930876682 | 0.0662215540 | nan |
| Regime | strain | 0.359 | 0.2644418719 | 26.339% | 0.3226640055 | 0.2640832679 | nan |
| Regime | increment | 0.117 | 0.0924525231 | 20.981% | 0.1218083399 | 0.0922667316 | nan |
| Patient | initial | 1.71 | 0.6553715422 | 61.674% | 0.6554264325 | 0.6553669509 | nan |
| Patient | material | 0.116 | 0.0883932974 | 23.799% | 0.2655657549 | 0.0913252917 | nan |
| Patient | bed | 0.088 | 0.0679261390 | 22.811% | 0.2058085925 | 0.0697334154 | nan |
| Patient | lift | 0.0855 | 0.0667062237 | 21.981% | 0.1051746915 | 0.0663788624 | nan |
| Patient | strain | 0.365 | 0.2693664038 | 26.201% | 0.3331642867 | 0.2693505944 | nan |
| Patient | increment | 0.128 | 0.0964955773 | 24.613% | 0.1341427393 | 0.0963115829 | nan |

## Reproduction

From the benchmark root run `bash authoring/bme-104-ieeetmi-landmark-free-preoperative/b-controls/round2/run.sh harmonic strong_competent_baseline r1_winner static bypass nan mutate support`. Each replay uses the frozen tests, fresh public workspace and disposable offline ARM64 container. Native jobs are under `synth/b-verify-jobs/bme-104-ieeetmi-landmark-free-preoperative-{oracle,nop}`.

## Decision

**needs_a_repair**. The clean harmonic control scores 1.0 on all 25 cases, including all six regimes. The measurement model gives the spatial frequency, so each residual coordinate is exactly a linear combination of two known fields. An ordinary ridge fit can estimate those six weights alongside the motion parameters. This control does not enforce the fixed amplitude or use the oracle's phase constraint. It discards the nuisance weights when submitting the 22 commands. Compare `harmonic/fit.py` with `strong_competent_baseline/fit.py` under the replay directory.

The oracle and this baseline have nearly identical errors. For example, the baseline even has lower pooled calibrated lift error. Reducing the pooled material ceiling enough to reject 0.088978 mm would leave less than 2% slack for the oracle. Avoid fixing this by tightening thresholds alone. Recalibrate with the harmonic control, including independent seeds. Consider making partial-view inference depend on additional observed information across epochs that an unconstrained per-frame linear fit cannot recover. Document identifiability guarantees and verify that any revised task retains at least 15% oracle margin.

Round 1 failed all 17 completed patients before the 480 s timeout. Its first patient had material error 5.1679341778 mm against 0.116 mm. It terminated with TimeoutError('worker') . Missing aggregates are marked nan. Completed patient cases are preserved in r1_winner.json.
A separate post-freeze replay against the pre-existing verifier gave 278 passes and 0 failures. Run `bash authoring/bme-104-ieeetmi-landmark-free-preoperative/b-controls/round2/prior.sh harmonic` to reproduce. This auxiliary check does not enter the frozen score.
