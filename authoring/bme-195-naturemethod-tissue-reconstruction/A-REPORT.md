# Role A engineering report, Round 1

## Physical problem

Recover one section in its scanner frame from a mixed panel, two destructive proximity acquisitions and noisy deformation measurements. The pre-capture map sets the first exposure and depletes label available for the second. The first displaced map sets the next exposure. Both choices affect the observed counts and cannot be revised after commitment. Across epochs the same queries retain identities, share unknown avidities, and undergo opposing displacements linked by a recoil coefficient. Each smooth deformation composes two shears of determinant one. No volume conservation is assumed for individual random slips. A finite bin count saturates the observed pair signal after endpoint spill. All counts, including zeros and saturated observations, enter the experiment. This is a synthetic inverse problem grounded in the repository's real section geometry, labels and reverse sampler. The extra acquisition physics is a benchmark extension. There is no clinical or experimental validation claim.

The six private stresses are tag dropout along a strip, anisotropic expression fields, long recoil, strong barcode mixing, a dim high-background channel and lane effects with query-only groups. They share the acquisition model. Every draw includes both moving frames and both acquisitions. Every quantitative gate uses the same full cohort, with equal weight for each regime. Contact identities and original positions are scored on the sampler's terminal transition. Exposure quality, first displaced position and recoil position are scored on committed readouts. Greater initial illumination increases first-pass signal and spends more of a finite label reservoir.

## Execution and reference

The grader checks fixed files, stages just five modules and launches a persistent isolated Python worker with reduced privileges. It sends only the section and newly acquired observations over a pipe. A fixed-size numerical response is copied on every call. The parent owns hidden geometry, noise streams, the eight-step trajectory, and all scoring. Fresh counts are generated after the relevant aim. Extra replays check causality, response to both count channels, repeatability, class and lane relabeling and row permutations. The worker checks shapes, dtype, thread limits, encoder construction and input immutability. This separation enforces the ordinary model interface. It does not provide an OS security boundary against malicious submissions. The three immutable modules and the two starter hashes are pinned. The public smoke checks only the calling convention.

The two submitted reference hooks stay inside the existing model. SelfAttention propagates detector variance through linear unmixing and evaluates conditional spatial evidence over the anchor frame. Model refines this estimate under the full correlated panel law. A Schur complement reuses the fixed landmark block. A conditional grid excluding each query in turn tests for distant alternative matches. The model accepts a joint refit only when it improves the panel likelihood. Optimization in the displaced coordinates makes the calibrated inverse shears explicit and links the original position and local motion to both maps. The broad fit uses effective yield as a latent coordinate. The second fit shares log avidity across captures, re-evaluates both focus terms at the committed aims, and includes first-pass consumption and finite occupancy after spill. Each fit also estimates the shear coefficients against the scan likelihood. The molecular fit is summarized by its full Fisher information matrix for both capture stages. This quadratic approximation keeps cross-query dependence and avoids refactoring the molecular covariance during every motion update. The final return accounts for the residual state term of the reverse transition. The solution has no access to the tissue table, seeds of the experiment, hidden scores or thresholds.

## Reconstruction of the previous winner

The solved trial ends in LReK3KH. The exported artifacts held no source snapshot. The ten source-writing commands in the agent trajectory were replayed in order, omitting unrelated diagnostic invocations and copies to temporary backups. The separate command log confirms all ten contents and successful exit codes. Run `python3 r0/verify_replay.py` to compare the script against the logged commands and reproduce both exact bytes in a temporary directory. The control copies these files unchanged. It uses joint molecular and Poisson optimization, relocation, geometric starts and terminal sampler compensation. The retained call schema lets it complete all epochs. It models the original stationary assay.

The other controls are a joint motion-aware fit with per-pass yield random effects and plug-in calibration, a scan-only transport of the joint molecular map with zero local slip, a standalone kernel ridge predictor outside the imported path, and the unchanged starter. The standalone and untouched submissions produce the same pipeline scores by design. Only the first three controls exercise competing integrated reconstruction methods.

## Calibration record

Initial dose and cross-talk pilots informed count scale, shared avidity, finite capacity and calibration noise. The first 32-draw suite passed seed 1910602078 but missed the requested safety margin on recoil and localization. We retained those samples, added eight per regime, and recalibrated with all 40. The full-matrix pilot on the expanded suite passed seed 3204557429 with a 152.32 s runtime under concurrent load. Its illumination and broad worst margins were below target. It is recorded under evidence/r1/pilot40. Neither that time nor those results qualify as release evidence. Two superseded pilot runs ended early and have partial logs only. A Schur complement pilot on 105677841 improved runtime but still had less than 15% headroom for the worst recoil, localization and contact errors. Carrying full Fisher information into the motion fits reduced runtime further. The first Fisher approximation passed development and calibration seed 3908937469. The latter had under 15% on broad and recoil guards. We then recalibrated the published pooled and worst limits, with the same observations, scoring functions, oracle and controls. Calibration data are kept under evidence/r1/guard-pilot. No sample or regime was removed.

A subsequent check with seed 2339385298 passed all checks but fell short of the requested reference margin in the lane regime. A few false molecular modes caused large outliers. The within-section conditional recheck reduced the lane error on those 40 sections from 0.00543609 to 0.00495385. We stopped its superseded repeats and retained the diagnostics in evidence/r1/fisher. This correction changed only the reference hooks. The verifier, observations, public requirements, limits and all five control implementations stayed identical. The reference makes no decisions based on the seed, evaluation regime or test index.

The corrected model passed both development and seed 3629766083. The single shared recoil ceiling left wide margins on sections with smaller displacements. We tried separate ceilings based on the per-axis recoil scale divided by exposure width. This preserves a stricter physical bound when motion is small. We tightened the pooled recoil ceiling and the common reference guard. No model, physical law, sample count or input changed in this calibration. Both the original and corrected implementations and the prior measurements are retained privately for audit.

The intermediate per-axis rule assigned an oblique high-displacement acquisition to the standard group. On seed 937892849 the oracle scored 1.0 but had only 8.3% margin for that acquisition on recoil tracking. The release rule uses the square root of the expected squared radial displacement in two dimensions. This gives the long-motion class when √2 kσ exceeds two focus widths. We updated both tracking guards and the reference guard. The intermediate pilot logs are in evidence/r1/axial. The two pending control runs for that intermediate version were stopped and replaced by full controls using the release verifier. All performance and discrimination claims below use the release verifier. The oracle stayed byte-identical for the displacement calibration and final holdout.

The file `evidence/r1/freeze.sha256` covers all test files, the reference and the contract. We used the first eight hexadecimal digits of its SHA-256 as an unsigned integer for the first validation deck. After observing variability on the first deck, we committed two additional validation decks from the next two consecutive 32-bit blocks of that digest. All three appear in the report, without removing the first. The private runner changes only the seed assignment in a disposable copy of the verifier. Repeats use new containers. All geometry and observations are regenerated for each independent seed. Validation measures generalization to new draws from the same tissue example and forward model. The measured margins are empirical and do not bound performance on arbitrary seeds or on other tissue sources.

## Independent checks

The private probe verifies the deformation inverse, unit Jacobian determinant, both stochastic matrix sums, count symmetry and capacity, both aim responses, depletion and the terminal reverse step. A direct full-matrix Gaussian information trace agrees with the directional quadratic form to better than 1e−7 relative error. Fifteen two-sided directional differences for each of the one- and two-capture objectives agreed with the analytic gradients to less than 1e−5 using denominator max(1, absolute analytic derivative). See evidence/r1/grad.log. The public smoke has no simulator, clinical stresses, calibration draw or quality test.

## Docker verification

All release runs used the ARM64 compbio image (`bmebench-a-bme-195-naturemethod-tissue-reconstruction:r1`), two CPUs, all four thread caps set to two, a 3 GiB cgroup and no network. All 46 checks passed on each oracle run. Times include the shell wrapper around the verification worker and exclude image startup. Runtime margin uses the stricter 570 s cutoff. Memory is the sum of the two process high-water marks.

| Oracle run | Seed | Reward | Wall s | Runtime factor | Peak MiB |
|---|---:|---:|---:|---:|---:|
| dev | 473291 | 1.0 | 110.975 | 5.14× | 1097.7 |
| dev-repeat | 473291 | 1.0 | 100.118 | 5.69× | 1097.5 |
| fresh | 4165334387 | 1.0 | 115.558 | 4.93× | 1098.2 |
| fresh-repeat | 4165334387 | 1.0 | 111.003 | 5.13× | 1098.7 |
| fresh2 | 3967346569 | 1.0 | 104.063 | 5.48× | 1099.1 |
| fresh2-repeat | 3967346569 | 1.0 | 70.065 | 8.14× | 1098.4 |
| fresh3 | 1259218888 | 1.0 | 95.760 | 5.95× | 1098.8 |
| fresh3-repeat | 1259218888 | 1.0 | 73.711 | 7.73× | 1098.2 |

Each rerun reproduces all 35 aggregate entries exactly. The three fresh decks each have 240 different draws. Validation mean gives the equal-weight mean within each regime across the decks before taking the binding regime. Each deck is graded independently. The mean has no effect on reward. Margins in parentheses equal 100 × (1 − error / ceiling). For each metric the binding regime has the largest ratio of regime mean to its applicable ceiling. The standard recoil ceiling is 0.01164. When the root mean square radial recoil exceeds two first-pass exposure widths the ceiling is 0.01258. The oblique and long-recoil regimes meet that condition. The original errors enter the pool unchanged.

| Lock | illumination | broad | recoil | reference | contact |
|---|---:|---:|---:|---:|---:|
| pooled ceiling | 0.18700000 | 0.01380000 | 0.01145000 | 0.00590000 | 0.05120000 |
| dev pooled | 0.15081161 (19.35%) | 0.01108950 (19.64%) | 0.00927087 (19.03%) | 0.00464029 (21.35%) | 0.04067615 (20.55%) |
| fresh pooled | 0.15235799 (18.53%) | 0.01119745 (18.86%) | 0.00934631 (18.37%) | 0.00475145 (19.47%) | 0.04010882 (21.66%) |
| fresh2 pooled | 0.15273190 (18.33%) | 0.01098466 (20.40%) | 0.00925835 (19.14%) | 0.00475383 (19.43%) | 0.04069475 (20.52%) |
| fresh3 pooled | 0.15173671 (18.86%) | 0.01118698 (18.93%) | 0.00946748 (17.31%) | 0.00471044 (20.16%) | 0.04062965 (20.65%) |
| validation mean pooled | 0.15227553 (18.57%) | 0.01112303 (19.40%) | 0.00935738 (18.28%) | 0.00473857 (19.69%) | 0.04047774 (20.94%) |
| dev binding ceiling | 0.19700000 | 0.01430000 | 0.01164000 | 0.00608000 | 0.05280000 |
| dev worst | 0.15757038 (20.02%) | 0.01162449 (18.71%) | 0.00955638 (17.90%) | 0.00480031 (21.05%) | 0.04241071 (19.68%) |
| fresh binding ceiling | 0.19700000 | 0.01430000 | 0.01164000 | 0.00608000 | 0.05280000 |
| fresh worst | 0.16289539 (17.31%) | 0.01227304 (14.17%) | 0.01021361 (12.25%) | 0.00499659 (17.82%) | 0.04227121 (19.94%) |
| fresh2 binding ceiling | 0.19700000 | 0.01430000 | 0.01164000 | 0.00608000 | 0.05280000 |
| fresh2 worst | 0.16401318 (16.74%) | 0.01165962 (18.46%) | 0.00953082 (18.12%) | 0.00495565 (18.49%) | 0.04313616 (18.30%) |
| fresh3 binding ceiling | 0.19700000 | 0.01430000 | 0.01164000 | 0.00608000 | 0.05280000 |
| fresh3 worst | 0.16279053 (17.37%) | 0.01155654 (19.19%) | 0.00966453 (16.97%) | 0.00490110 (19.39%) | 0.04176897 (20.89%) |
| validation mean binding ceiling | 0.19700000 | 0.01430000 | 0.01164000 | 0.00608000 | 0.05280000 |
| validation mean worst | 0.16323303 (17.14%) | 0.01171464 (18.08%) | 0.00979469 (15.85%) | 0.00483562 (20.47%) | 0.04159226 (21.23%) |

### Per-regime oracle errors

| Seed and regime | illumination | broad | recoil | reference | contact |
|---|---:|---:|---:|---:|---:|
| dev strip | 0.15128260 | 0.01100982 | 0.00894887 | 0.00444474 | 0.03892299 |
| dev oblique | 0.15757038 | 0.01085086 | 0.00907251 | 0.00468262 | 0.04112723 |
| dev recoil | 0.14950789 | 0.01140548 | 0.01011527 | 0.00474940 | 0.04171317 |
| dev crossfeed | 0.14325713 | 0.01162449 | 0.00955638 | 0.00480031 | 0.04241071 |
| dev dim | 0.15527876 | 0.01111851 | 0.00908888 | 0.00462381 | 0.03909040 |
| dev lane | 0.14797288 | 0.01052786 | 0.00884332 | 0.00454085 | 0.04079241 |
| fresh strip | 0.15070635 | 0.01060072 | 0.01021361 | 0.00468277 | 0.03931362 |
| fresh oblique | 0.16289539 | 0.01121666 | 0.00854652 | 0.00461414 | 0.04001116 |
| fresh recoil | 0.15124212 | 0.01227304 | 0.01002705 | 0.00488957 | 0.04227121 |
| fresh crossfeed | 0.14111261 | 0.01132597 | 0.00897894 | 0.00477468 | 0.03948103 |
| fresh dim | 0.15490835 | 0.01073190 | 0.00902093 | 0.00455094 | 0.03808594 |
| fresh lane | 0.15328312 | 0.01103640 | 0.00929081 | 0.00499659 | 0.04148996 |
| fresh2 strip | 0.15332265 | 0.01085533 | 0.00953082 | 0.00472612 | 0.03953683 |
| fresh2 oblique | 0.16401318 | 0.01079635 | 0.00901895 | 0.00495565 | 0.04313616 |
| fresh2 recoil | 0.15306847 | 0.01165962 | 0.00962028 | 0.00465121 | 0.04026228 |
| fresh2 crossfeed | 0.14267662 | 0.01128556 | 0.00942142 | 0.00483107 | 0.04029018 |
| fresh2 dim | 0.15257753 | 0.01099950 | 0.00910606 | 0.00472755 | 0.04185268 |
| fresh2 lane | 0.15073297 | 0.01031160 | 0.00885258 | 0.00463135 | 0.03909040 |
| fresh3 strip | 0.15102694 | 0.01106582 | 0.00963965 | 0.00449253 | 0.04037388 |
| fresh3 oblique | 0.16279053 | 0.01155654 | 0.00900418 | 0.00484813 | 0.04162946 |
| fresh3 recoil | 0.15436084 | 0.01121127 | 0.00999791 | 0.00462569 | 0.04020647 |
| fresh3 crossfeed | 0.14166922 | 0.01146289 | 0.00966453 | 0.00490110 | 0.04176897 |
| fresh3 dim | 0.15253319 | 0.01100514 | 0.00909193 | 0.00463216 | 0.03886719 |
| fresh3 lane | 0.14803955 | 0.01082022 | 0.00940668 | 0.00476304 | 0.04093192 |

The following individual means have more than 28% slack. All are outside the binding regime for their metric.

* fresh oblique recoil 32.06%
* fresh crossfeed illumination 28.37%
* fresh2 oblique recoil 28.31%
* fresh3 oblique recoil 28.42%
* fresh3 crossfeed illumination 28.09%

The following binding margins are outside the 15–24% design target. All individual comparisons passed the actual task thresholds.

* fresh worst, broad 14.17%
* fresh worst, recoil 12.25%

The first validation seed missed two margin targets. Neither the observations nor the ceilings were revised in response. Both additional seeds were fixed by the byte order of the same manifest hash. A point estimate inside the band on the combined validation set does not imply that every new seed has those margins.

## Private controls

| Control | Reward | Failed regimes | illumination | broad | recoil | reference | contact | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 6/6 | 0.38577343 | 0.16255133 | 0.33178031 | 0.31329291 | 0.53274740 | 332.812 |
| strong_competent_baseline | 0.0 | 6/6 | 0.15116472 | 0.01117576 | 0.00973519 | 0.00659085 | 0.04775391 | 231.692 |
| decoupled_or_static | 0.0 | 6/6 | 0.15116472 | 0.03839738 | 0.04489763 | 0.01348022 | 0.11142578 | 31.226 |
| standalone_bypass | 0.0 | 6/6 | 0.84313023 | 0.24409486 | 0.24542357 | 0.23497949 | 0.92854818 | 8.866 |
| nop | 0.0 | 6/6 | 0.84313023 | 0.24409486 | 0.24542357 | 0.23497949 | 0.92854818 | 8.866 |

Both the recovered winner and the upgraded baseline completed the full suite, passed all non-quantitative checks and failed on measured reconstruction quality. The baseline passed the other four pooled metrics. Its reference errors exceeded 0.00608 in all six regimes.

| Regime | Winner reference | Baseline reference | Oracle reference |
|---|---:|---:|---:|
| strip | 0.26333581 | 0.00631531 | 0.00444474 |
| oblique | 0.30435545 | 0.00647456 | 0.00468262 |
| recoil | 0.24712979 | 0.00666547 | 0.00474940 |
| crossfeed | 0.38137344 | 0.00680207 | 0.00480031 |
| dim | 0.29542521 | 0.00665238 | 0.00462381 |
| lane | 0.38813774 | 0.00663535 | 0.00454085 |
| pooled | 0.31329291 | 0.00659085 | 0.00464029 |

### Reproduction

From this private directory run `./build.sh`, then `./run.sh oracle` and `./run.sh oracle 4165334387`. Use `./validate-extra.sh 2` and `./validate-extra.sh 3` to replay the two additional validation suites twice. Pass each control name in place of oracle on the default seed. The runner copies the verifier inside the container and changes only the seed for the alternate suite. The release smoke and analytic checks use `./run.sh oracle smoke`, `./run.sh nop smoke` and `./run.sh oracle probe`. Remove the temporary image with `docker rmi -f bmebench-a-bme-195-naturemethod-tissue-reconstruction:r1 || true`. See `evidence/r1` for the release logs, freeze digest, gradient audit and replay comparison. Run `python3 report.py` to validate the stored numeric evidence. The provenance file records the source revision, extraction and benchmark extensions. The public handoff lists only the public inputs.
