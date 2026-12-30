# Round 1 Role A verification

## What changed

This remains a single transcranial ultrasound bench task. The commissioned 16-sector cap now has eight paired pad loads and eight slower deformation coordinates. A calibrated 32×16 sensitivity matrix couples both to zero-mean delay and log transmission. Each new epoch can include abrupt reseating. Three short magnitude scans see only the transition, with the last commanded sample at about 68% settling. The detector retains envelope history in command time. Trigger slips, drift and circular adjacent corruption act in recorded time. Fields are requested at the settled state. No hidden information enters the requested drives.

Each phantom uses all 48 frozen forward volumes. Every session consists of commissioning and eight updates. The private generator yields one packet, waits for the full reply, validates it and adds its squared pressure to the running exposure before continuing. An earlier prediction cannot be repaired. The two replay sessions use a second worker in reverse session order with exact byte checks over D, A and pressure. There are 432 scored sessions, 3,888 commitments and 46,656 held-out 12³ volumes per suite, excluding replay.

The six regimes cover rotated geometry, split delay clusters, heterogeneous attenuation with muted probes, late settling, high detector memory and mixed aperture dropout. Each has its own six loss ceilings. Each pooled ceiling is stricter than the average of the corresponding local ceilings. The pointwise peak guard, frozen forward, units, synthesis, finiteness and state bounds are hard validity checks. They cannot be traded for a better aggregate score. Public smoke exercises only the initial interface on dummy data.

## Scope and grounding

The private source map and paper qualification remain in PROVENANCE.md. The upstream checkout resolves to a51acc7c6f0e2626703f02bf4137d1ce3daa30f2. The five source modules, MIT notice, compact synthetic-trained parameter vector and bank loader are byte-identical to the archive. The operator still uses the dual coordinate encoder, CT stem, conditioned latent transformer and query decoder. A trusted import from verified prefixes independently checks the kernel and synthesizes every volume. The pressure envelope, peak and half-maximum support follow the upstream field evaluation setting. The coherent sector model, pad dynamics, electronic transients and equal-dwell squared-pressure exposure are synthetic bench extensions. They have no patient validation or therapeutic dose interpretation.

## Recovered solver and reference

The directory a-controls/r0_winner contains the winning workspace edits. r1/recover.py extracts the five write blocks from the supplied trial's rollout at zero-based lines 37, 54, 63, 72 and 124 and replays them against the archived starter. r1/recovery.log records the rollout digest and four file digests. The installer copies those exact files. The archived Docker verifier yielded 1.0 with 93/93 checks. The original and recovered results agree on every check except measured memory, with identical metric values. Only elapsed time and memory measurements differ in the full receipts.

The same code completed 27 Round 1 epochs before the repeated physical failure stop. It passed integrity checks and produced an initial response error of 0.006439 on those three sessions. Re-estimating from the commissioning acquisition misses later pad changes. The worst relative peak error reached 0.433122 against the hard 0.12 bound. The break is numerical and physical, with no missing arguments or incompatible shapes.

The reference fits robust multi-band phasors, fixes delay gauge by pairwise consensus and jointly profiles burst rotations, impulses and affine electronics. During tracking it carries covariance over load and creep, jointly estimates the prior endpoint and innovation, and profiles scan timing and corruption under the causal detector response. It compares competing discrete loads after continuous refinement. The solution receives no root seeds, regime labels or truth.

The design trials showed that a monitor lasting the entire settling interval let a one-step conditional fit approach the reference. Ending the scan early forces actual prediction of the remainder. In testing, an ambiguous jump defeated selection by initial residual. Reprofiling plausible competing histories resolved it. A separate pilot exposed transmission overshoot, now bounded in the reference. Proposed true loads are drawn conditionally within the physical bounds, as specified. No sessions are discarded based on solver errors.

## Final Docker matrix

The final suite ran in fresh network-disabled Linux ARM64 containers with two CPUs, 3072 MiB, no GPU, no swap expansion and --rm. Each test starts from the public build. Setup and tests are staged behind /root and copied into private directories. The candidate runs as uid and gid 65534 with no supplementary groups. Wall times include test.sh and interpreter startup. Memory is cgroup memory.peak for the whole container.

| Run | Reward | Checks | Seconds | MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 66/66 | 66.976 | 640.82 |
| dev2 | 1.0 | 66/66 | 79.322 | 641.17 |
| fresh1 | 1.0 | 66/66 | 74.885 | 642.79 |
| fresh2 | 1.0 | 66/66 | 65.200 | 640.14 |
| r0_winner | 0.0 | 13/15 | 24.195 | 652.65 |
| strong_competent_baseline | 0.0 | 34/66 | 88.498 | 640.25 |
| decoupled_or_static | 0.0 | 13/15 | 3.679 | 634.38 |
| standalone_bypass | 0.0 | 13/15 | 5.381 | 627.55 |
| nop | 0.0 | 13/14 | 3.965 | 595.36 |

Worst oracle wall time was 79.322 s. This leaves 7.56× against the 600 s budget and 6.81× against the internal deadline. Smoke also passed as uid 65534. Each oracle run passed all 66 checks. Repeated runs reproduced the entire check list including all numerical values and replay checks, with no rounding before comparisons.

## Calibration and independent validation

Development root 582370146 and pilot root 3760218849 informed the initial limits. A first holdout at 155942552550846 passed twice but had a low 11.64% memory-regime exposure margin and a high 26.38% shadow exposure margin. That suite became calibration data. The revised limits adjust oblique transmission and four exposure ceilings. The scoring implementation, phantom generation and oracle stayed fixed. After verifying exact equality of all public and private thresholds, a new independent root 207418481112932 was drawn. Only the private root seed changes on validation. No phantom selection, trial selection or randomized restart at grading time.

Headroom is 100 × (1 − loss / ceiling). All 42 limits per suite are included below. Margins range from 15.25% to 23.73%. The maximum pointwise relative peak errors across the development and validation suites were 0.072357 and 0.073152 against the 0.12 guard.

### Development

| Group | Commission | Delay µs | Log tx | Field | Half-max | Exposure |
|---|---:|---:|---:|---:|---:|---:|
| oblique | 0.0064782 (20.02%) | 0.0110264 (18.92%) | 0.0106764 (19.42%) | 0.0201585 (19.04%) | 0.0218515 (18.77%) | 0.0076266 (17.55%) |
| split | 0.0064426 (19.47%) | 0.0109354 (18.39%) | 0.0100872 (18.65%) | 0.0198827 (18.51%) | 0.0215485 (18.69%) | 0.0072790 (15.85%) |
| shadow | 0.0067620 (21.37%) | 0.0097902 (19.09%) | 0.0100133 (19.89%) | 0.0180876 (19.61%) | 0.0192573 (19.76%) | 0.0066720 (17.12%) |
| late | 0.0064913 (19.86%) | 0.0108291 (18.58%) | 0.0102851 (18.37%) | 0.0197179 (18.86%) | 0.0214827 (18.63%) | 0.0067307 (20.82%) |
| memory | 0.0063257 (21.91%) | 0.0104855 (19.96%) | 0.0095429 (19.81%) | 0.0191354 (19.60%) | 0.0211094 (19.43%) | 0.0066683 (20.62%) |
| dropout | 0.0067981 (20.95%) | 0.0105948 (19.12%) | 0.0104779 (19.40%) | 0.0194639 (19.57%) | 0.0209496 (19.73%) | 0.0069081 (22.81%) |
| pooled | 0.0065497 (19.14%) | 0.0106102 (17.75%) | 0.0101805 (17.90%) | 0.0194077 (17.76%) | 0.0210332 (17.84%) | 0.0069808 (17.87%) |

### Independent validation

| Group | Commission | Delay µs | Log tx | Field | Half-max | Exposure |
|---|---:|---:|---:|---:|---:|---:|
| oblique | 0.0065495 (19.14%) | 0.0110941 (18.43%) | 0.0105452 (20.41%) | 0.0203100 (18.43%) | 0.0220061 (18.19%) | 0.0075451 (18.43%) |
| split | 0.0064286 (19.64%) | 0.0109077 (18.60%) | 0.0098814 (20.31%) | 0.0196720 (19.38%) | 0.0211965 (20.01%) | 0.0067534 (21.93%) |
| shadow | 0.0069428 (19.27%) | 0.0096475 (20.27%) | 0.0099060 (20.75%) | 0.0177536 (21.10%) | 0.0190433 (20.65%) | 0.0067563 (16.07%) |
| late | 0.0061781 (23.73%) | 0.0105842 (20.42%) | 0.0100137 (20.53%) | 0.0193127 (20.52%) | 0.0208366 (21.07%) | 0.0072035 (15.25%) |
| memory | 0.0064304 (20.61%) | 0.0105781 (19.25%) | 0.0096639 (18.79%) | 0.0192180 (19.25%) | 0.0210712 (19.58%) | 0.0065702 (21.78%) |
| dropout | 0.0071211 (17.20%) | 0.0107214 (18.16%) | 0.0106141 (18.35%) | 0.0195037 (19.41%) | 0.0211444 (18.99%) | 0.0072895 (18.55%) |
| pooled | 0.0066084 (18.41%) | 0.0105888 (17.92%) | 0.0101040 (18.52%) | 0.0192950 (18.24%) | 0.0208830 (18.43%) | 0.0070197 (17.42%) |

## Control evidence

All five final controls pass static integrity. Only the untouched nop stops at a missing method. The private receipts record each failure. The early exit rule stops if all three opening sessions of a regime violate a mandatory physical check.

* r0_winner uses the recovered solver unchanged as described above.
* decoupled_or_static implements the full commissioning inverse once and keeps the result fixed. It completed three sessions with a maximum peak error of 0.432602. A preliminary packaging error in this control was fixed before scoring it.
* standalone_bypass substitutes an analytical CT plate attenuation model for the learned envelope. It uses the same tracker and compound synthesis. It fails the independent complex kernel and pressure checks.
* nop leaves the starter untouched and raises NotImplementedError in frames.
* strong_competent_baseline uses the same initial inverse, drift model, detector, shock comparison, exact clock and corruption search, continuous load prior and nonlinear fit. It conditions on the previous endpoint as fixed. The reference updates that endpoint jointly with the innovation and propagates the posterior covariance. The baseline completed every session and failed 6/6 regimes. Negative percentages below are ceiling violations.

| Group | Commission | Delay µs | Log tx | Field | Half-max | Exposure |
|---|---:|---:|---:|---:|---:|---:|
| oblique | 0.0064782 (20.02%) | 0.0146322 (-7.59%) | 0.0128557 (2.98%) | 0.0268427 (-7.80%) | 0.0294429 (-9.45%) | 0.0092287 (0.23%) |
| split | 0.0064426 (19.47%) | 0.0139512 (-4.11%) | 0.0119890 (3.31%) | 0.0254215 (-4.19%) | 0.0276781 (-4.45%) | 0.0087359 (-0.99%) |
| shadow | 0.0067620 (21.37%) | 0.0131204 (-8.43%) | 0.0119590 (4.33%) | 0.0242689 (-7.86%) | 0.0260379 (-8.49%) | 0.0083663 (-3.93%) |
| late | 0.0064913 (19.86%) | 0.0162116 (-21.89%) | 0.0134283 (-6.57%) | 0.0295352 (-21.54%) | 0.0323514 (-22.54%) | 0.0084668 (0.39%) |
| memory | 0.0063257 (21.91%) | 0.0131293 (-0.22%) | 0.0111831 (6.02%) | 0.0238625 (-0.26%) | 0.0263174 (-0.45%) | 0.0079870 (4.92%) |
| dropout | 0.0067981 (20.95%) | 0.0145338 (-10.94%) | 0.0129971 (0.02%) | 0.0267753 (-10.64%) | 0.0290815 (-11.42%) | 0.0086123 (3.77%) |
| pooled | 0.0065497 (19.14%) | 0.0142631 (-10.57%) | 0.0124020 (-0.02%) | 0.0261177 (-10.67%) | 0.0284849 (-11.27%) | 0.0085662 (-0.78%) |

## Reproduction and handoff

Use r1/build.sh, r1/final.sh, r1/check_results.py and r1/audit.py from this authoring directory, then remove the temporary build with docker rmi -f bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r1. Each private r1/<run>.json contains the full check records, and the matching log contains shell timing, reward and memory. r1/archived.json and r1/recovery.log document the positive Round 0 control. r1/preliminary contains the earlier holdout. The audit compares the public artifact hashes, frozen source, license, prefix offsets, public and private limits and anonymity scan. PUBLIC-HANDOFF.md contains only public information. The previous B and C reports describe Round 0. This is Role A Docker verification pending independent Round 1 review.
