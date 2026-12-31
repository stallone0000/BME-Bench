# Round 0 systems report

## Scope and fit

The benchmark extends the contrast-phase organization problem in §§2–5 of the seed paper. A site has lost Series UID associations after export. Four breath holds cover the same axial positions. The solver must recover a complete partition, quantify uncertainty and decide which original header blocks can enter a downstream series classifier. The endpoint is series organization, without any patient-level diagnostic claim. The task can be evaluated entirely on CPU. No GPU slot or compose override is needed.

The original imaging backbone is replaced by a quantitative regional log-signal projection. The direct upstream operations are the visual self-attention, observed-only dictionary with value modulation, bidirectional multi-head fusion with residual streams, learned slice pooling and classification head. The frozen CPU checkpoint is calibrated once on separate phantoms. The calibrated network scores the incoming singletons and the reference and reconstructed multi-slice stacks. A hash check protects the installed model prefixes and parameters. Unmodified modules raise at the first missing extension. The private grader computes stack drift itself, so a returned scalar or independent prediction file cannot stand in for that forward pass. The two extension methods live in the actual encoder and fusion classes. The private source-audit.py confirmed matching syntax trees for six classes after removing standalone strings and the two extensions. See PROVENANCE.md for exact locations and changes.

## Physics and inference

The test generator forms spoiled gradient echo magnitudes from regional T1 and proton density with bolus-dependent relaxation at a 4 ms repetition time, varying flip, vascular partial volume, spatial receive drift, common anatomy, fine structure correlated within a breath hold, motion streaks and complex noise. Each frame supplies five 5×5 magnitude ROIs. Station order survives export but candidate order does not. Wrong headers share a latent donor across fields and can persist across a contiguous slab. Authentic but rounded, sparsely observed and biased tags provide counterexamples to simple disagreement rejection.

Each run covers 9,216 independent exams across 12 regimes and 387,072 regional frames. IDs 0–11 respectively emphasize a mixed reference site, severe field loss, frequent copying, weak enhancement, low SNR, delayed bolus, receiver drift, streaks, timing jitter, compound low SNR and copying, strong enhancement with gain variation, and mixed motion with delayed wash-in. Each profile changes multiple acquisition or failure parameters. Each regime has two 384-exam blocks evaluated independently, with no training or shared test-time state.

The reference combines robust tissue ratios and frozen frame scores with spatial transitions from relative gain, through-plane differences and row-centered texture. It propagates joint permutation beliefs along the stack. A second chain tracks donor identity per acquisition. Leave-one-station-out donor messages exchange evidence with the permutation chain. Marginal validity is converted to balanced trust and the second extension reduces uncertain metadata influence during final routing. This is deterministic numerical inference. Uncertain routes can reduce squared error while breaking an exam. Indiscriminate rejection protects against copies but erases valuable timing information and shifts the pooled readout.

## Contract audit

The public contract defines all array axes, phase order, spatial directions and pitch, clock normalization, field source semantics, missing versus observed zero, candidate alignment, full symmetric context, no padding, hard permutation tie order, inclusive retention threshold and 20-component readout comparison. Each lock and averaging order is public. The only smoke uses a single constant input. The private worker stream contains pixels and incomplete tags only. The integrity check and process separation are functional safeguards, not a hostile-code sandbox. This is a regional signal benchmark with synthetic calibrated model outputs. It does not assess full-field segmentation, file parsing or real-world clinical performance.

## Evaluation protocol

Harbor 0.28.0 validated task.toml. The image was built from the authorized local ARM64 base with the exact development tag. The private run-final.sh script records the resource flags and read-only mounts. It invokes the shipped test.sh in fresh offline containers, with 3 GiB memory and swap combined, two CPUs, four thread limits set to two, and automatic removal. All grading uses the shipped frozen text vector. The test.sh reward is initialized to zero and becomes one only after complete verification.

The development origins are 671315 and 319561. Fresh origins 7381602 and 7029848 were first run after freezing inference, using the same profile definitions and independent PRNG streams. Only the default origin changes in the held-out verifier. Pilot results are kept separate. The fresh run informed a final adjustment of the severity-specific ceilings for high-noise and compound profiles. No model, inference, phantom or pooled threshold changed in response. The independent draw tests algorithm generalization, not a prospective clinical validation of the thresholds.

## Oracle proof

| Clean run | Reward | Verifier seconds | 600 s factor | Peak GiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 24.227 | 24.77× | 0.984 |
| dev2 | 1.0 | 25.099 | 23.91× | 0.991 |
| fresh1 | 1.0 | 29.806 | 20.13× | 0.994 |
| fresh2 | 1.0 | 27.040 | 22.19× | 0.982 |

Both pairs agree exactly at printed precision for every regime and at full reported precision for every pooled loss. Headroom is 100 × (1 − loss / upper limit). For each worst-case lock, use the largest ratio across individual regimes, applying the relevant cap before taking the maximum. Percentages do not average easy regimes into the worst-case lock.

| Pooled loss | Cap | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Routing | 0.0468 | 0.03888665 | 16.91% | 0.03845635 | 17.83% |
| Broken exams | 0.107 | 0.08865017 | 17.15% | 0.08810764 | 17.66% |
| False retention | 0.244 | 0.19773308 | 18.96% | 0.19966597 | 18.17% |
| False rejection | 0.164 | 0.13225373 | 19.36% | 0.13308626 | 18.85% |
| Readout drift | 0.0172 | 0.01388877 | 19.25% | 0.01423946 | 17.21% |

| Worst lock | Dev regime | Error / cap | Margin | Fresh regime | Error / cap | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Routing | 4 | 0.0763111 / 0.095 | 19.67% | 4 | 0.0797856 / 0.095 | 16.02% |
| Broken exams | 9 | 0.2239583 / 0.272 | 17.66% | 4 | 0.1927083 / 0.23 | 16.21% |
| False retention | 4 | 0.2186730 / 0.273 | 19.90% | 9 | 0.2492416 / 0.3 | 16.92% |
| False rejection | 8 | 0.1774800 / 0.22 | 19.33% | 8 | 0.1806486 / 0.22 | 17.89% |
| Readout drift | 8 | 0.0215085 / 0.027 | 20.34% | 9 | 0.0250934 / 0.03 | 16.36% |

Every run passed the discrete invariants with zero violations. These include frozen-source integrity, array shape and type, finite probabilities, empty-header suppression, row and column mass, and the hard bijection at each station. No percentage slack applies to a zero-violation requirement.

## Negative controls

The static model uses the trained singleton logits and a tag agreement estimate, with exact within-station permutation marginals. The strongest comparison uses robust ROI summaries and tissue templates, explicit clean/donor likelihoods, all 24 permutations, annealed six-step patient-specific re-estimation, leave-one-station-out quadratic gain trends, adjacent patch correlations, bidirectional donor smoothing and trust-aware routing. It receives the same calibrated scores as the reference. Its local alternating updates approximate inter-station assignment dependencies. Earlier, easier pilots without this texture and corruption coupling did not reliably distinguish the competent approach.

| Control | Reward | Verifier seconds | Peak GiB | Outcome |
|---|---:|---:|---:|---|
| nop | 0.0 | 6.761 | 0.764 | Unimplemented encoder hook |
| standalone_bypass | 0.0 | 7.220 | 0.763 | Independent assignment executable leaves both required hooks untouched |
| decoupled_or_static | 0.0 | 16.388 | 0.925 | Pooled failures on Routing, Broken exams, False retention, False rejection, Readout drift |
| strong_competent_baseline | 0.0 | 25.263 | 0.945 | Pooled failures on Routing, Broken exams |

The strong control breached two local limits together in regimes 6, 7, 8, 9. The pass gate is conjunctive.

| Numerical control | Routing | Broken exams | False retention | False rejection | Readout drift |
|---|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.3694642 | 0.7777778 | 0.5005184 | 0.3944450 | 0.1096227 |
| strong_competent_baseline | 0.0628397 | 0.1561415 | 0.2056175 | 0.1424996 | 0.0154433 |

## Per-regime evidence

### dev1

| ID | Routing | Broken exams | False retention | False rejection | Readout drift | Local failures |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.0117689 | 0.0208333 | 0.1696120 | 0.1101383 | 0.0085372 | None |
| 1 | 0.0046971 | 0.0078125 | 0.2160482 | 0.1347366 | 0.0111739 | None |
| 2 | 0.0368063 | 0.0716146 | 0.1872531 | 0.1181277 | 0.0142684 | None |
| 3 | 0.0341869 | 0.0820312 | 0.1972329 | 0.1326621 | 0.0135988 | None |
| 4 | 0.0763111 | 0.1705729 | 0.2186730 | 0.1381783 | 0.0168015 | None |
| 5 | 0.0169729 | 0.0338542 | 0.1851329 | 0.1194472 | 0.0111831 | None |
| 6 | 0.0274973 | 0.0572917 | 0.1879030 | 0.1142355 | 0.0109133 | None |
| 7 | 0.0359301 | 0.0794271 | 0.2076683 | 0.1136766 | 0.0112465 | None |
| 8 | 0.0329102 | 0.0677083 | 0.2097212 | 0.1774800 | 0.0215085 | None |
| 9 | 0.0928233 | 0.2239583 | 0.2170424 | 0.1698321 | 0.0217385 | None |
| 10 | 0.0159841 | 0.0338542 | 0.1692779 | 0.1089354 | 0.0092613 | None |
| 11 | 0.0807516 | 0.2148438 | 0.2072321 | 0.1495951 | 0.0164345 | None |

### fresh1

| ID | Routing | Broken exams | False retention | False rejection | Readout drift | Local failures |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.0177690 | 0.0286458 | 0.2003347 | 0.1218219 | 0.0114641 | None |
| 1 | 0.0064925 | 0.0104167 | 0.2159827 | 0.1389328 | 0.0124480 | None |
| 2 | 0.0303692 | 0.0559896 | 0.1878784 | 0.1158892 | 0.0137014 | None |
| 3 | 0.0319583 | 0.0794271 | 0.1896970 | 0.1262243 | 0.0138219 | None |
| 4 | 0.0797856 | 0.1927083 | 0.1928568 | 0.1400756 | 0.0158085 | None |
| 5 | 0.0119369 | 0.0273438 | 0.1800973 | 0.1243271 | 0.0116165 | None |
| 6 | 0.0222208 | 0.0572917 | 0.1598896 | 0.1085690 | 0.0087242 | None |
| 7 | 0.0319890 | 0.0833333 | 0.1865335 | 0.1061227 | 0.0099652 | None |
| 8 | 0.0274888 | 0.0520833 | 0.2135053 | 0.1806486 | 0.0214891 | None |
| 9 | 0.1000953 | 0.2200521 | 0.2492416 | 0.1719240 | 0.0250934 | None |
| 10 | 0.0210323 | 0.0442708 | 0.1762692 | 0.1080689 | 0.0099210 | None |
| 11 | 0.0803386 | 0.2057292 | 0.2437054 | 0.1544312 | 0.0168203 | None |

### decoupled_or_static

| ID | Routing | Broken exams | False retention | False rejection | Readout drift | Local failures |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.3083391 | 0.6458333 | 0.4837332 | 0.3756707 | 0.1004078 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 1 | 0.3013327 | 0.6406250 | 0.4842470 | 0.4030193 | 0.0867943 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 2 | 0.4017535 | 0.8268229 | 0.5123335 | 0.3746384 | 0.1301224 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 3 | 0.3874400 | 0.8307292 | 0.5023554 | 0.4011084 | 0.1051749 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 4 | 0.3799633 | 0.7760417 | 0.4909350 | 0.3908867 | 0.1093321 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 5 | 0.3696887 | 0.7695312 | 0.5179776 | 0.3967846 | 0.1174205 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 6 | 0.3372433 | 0.7382812 | 0.5091217 | 0.3849305 | 0.0989877 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 7 | 0.3440619 | 0.7708333 | 0.4888158 | 0.3807638 | 0.0961666 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 8 | 0.3883826 | 0.8177083 | 0.4962960 | 0.4141616 | 0.1256901 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 9 | 0.4621500 | 0.8984375 | 0.5006276 | 0.4229178 | 0.1307292 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 10 | 0.3321315 | 0.7135417 | 0.4992083 | 0.3642530 | 0.1025632 | Routing, Broken exams, False retention, False rejection, Readout drift |
| 11 | 0.4210833 | 0.9049479 | 0.5205702 | 0.4242057 | 0.1120837 | Routing, Broken exams, False retention, False rejection, Readout drift |

### strong_competent_baseline

| ID | Routing | Broken exams | False retention | False rejection | Readout drift | Local failures |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.0245689 | 0.0625000 | 0.1707526 | 0.1203047 | 0.0097202 | None |
| 1 | 0.0166231 | 0.0403646 | 0.2130556 | 0.1430774 | 0.0119556 | None |
| 2 | 0.0523094 | 0.1197917 | 0.1881804 | 0.1279311 | 0.0153476 | None |
| 3 | 0.0482009 | 0.1289062 | 0.1945893 | 0.1404539 | 0.0137401 | Broken exams |
| 4 | 0.0874786 | 0.2031250 | 0.2163067 | 0.1418824 | 0.0174355 | None |
| 5 | 0.0366612 | 0.0872396 | 0.2003351 | 0.1265008 | 0.0125819 | None |
| 6 | 0.0696779 | 0.1731771 | 0.2096507 | 0.1317131 | 0.0134497 | Routing, Broken exams |
| 7 | 0.0605223 | 0.1562500 | 0.2117613 | 0.1250366 | 0.0124669 | Routing, Broken exams |
| 8 | 0.0632445 | 0.1523438 | 0.2217409 | 0.1868541 | 0.0246169 | Routing, Broken exams |
| 9 | 0.1354076 | 0.3333333 | 0.2306132 | 0.1821814 | 0.0250483 | Routing, Broken exams |
| 10 | 0.0414724 | 0.1015625 | 0.1822201 | 0.1245077 | 0.0105500 | None |
| 11 | 0.1179097 | 0.3151042 | 0.2282037 | 0.1595525 | 0.0184072 | Broken exams |

## Additional locked holdout

After all caps and the checkpoint were frozen, a further random origin was fixed in runs/blind-seed. The two independent blocks use 18021964 and 17670210. The blind verifier is identical apart from the default seed. Both runs returned 1.0 and matched in every printed metric. Wall times were 32.992 s and 36.680 s and peak memory was 0.978 GiB.

| Loss | Pooled | Pooled margin | Worst regime | Error / cap | Worst margin |
|---|---:|---:|---:|---:|---:|
| Routing | 0.03844425 | 17.85% | 4 | 0.0804993 / 0.095 | 15.26% |
| Broken exams | 0.08702257 | 18.67% | 9 | 0.2200521 / 0.272 | 19.10% |
| False retention | 0.20141629 | 17.45% | 1 | 0.2320128 / 0.273 | 15.01% |
| False rejection | 0.13341837 | 18.65% | 8 | 0.1785222 / 0.22 | 18.85% |
| Readout drift | 0.01405423 | 18.29% | 9 | 0.0244882 / 0.03 | 18.37% |

Logs are in runs/. This is a mechanical baseline gate. No frontier solver trial was conducted.
