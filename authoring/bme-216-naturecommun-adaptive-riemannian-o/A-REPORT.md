# Role A verification for Round 2

## Scope and source

The linked tree is at revision `9bd0b322f23a7aa8007f01530003367fcacaef38`. The Python class retains the protected prefix, multi-scale kernel selection, prediction-only gradient routing and custom backward scale. A private measurement instance evaluates the loss over warped 3D images on the GPU. The Apache license and modification notice remain in the workspace. PROVENANCE.md maps these operations, right composition, resolution transfer and inverse consistency to the source and paper. The phantom and SLOs are benchmark additions. This is a synthetic microscopy systems test with no patient data or clinical performance claim.

## Experimental design

The prior solution explained paired bead motion using a single smooth clamped field and two depth translations. The new forward model composes a smooth matrix displacement, tissue transport and per-channel affine scan distortion. The tissue itself generates the volumetric image measurements. Consequently even correct bead centers generally disagree with direct tissue correspondences. The scanner has drift, smooth gain and skew, gain resets and depth slips. Raw pixels use the inverse per-plane transform. Calibration and point localization use the forward transform.

Only 8D links per color are available for the first detector commitment. The next two commitments see 12D and 16D. Prior tables determine the corresponding measurement pyramids and enter the score irreversibly. Local shadows skew lateral coverage. Merged spots create biased subvoxel links with a common direction in a random band, in addition to coherent false matches and distant outliers. A Brier score evaluates the probability of a genuine link even when the centroid error is small.

The six competing losses capture mean tissue transfer, tail raw localization, association reliability, physical strain, cycle consistency relative to bending and full-footprint scan calibration. Overfitting the detector can absorb strain. Suppressing a whole band loses genuine links. Fitting bead motion alone confuses the gel with the tissue. Heavy smoothing reduces cycle error but removes expansion. Pooled limits are strictly below the weighted regime limits under each of the three complementary exposure splits. Every individual acquisition regime has its own six ceilings. Per-return checks bound slope, translation, movement and clamping. Both final maps face eight orientation checks per cell. This is a discrete test and does not prove a continuous diffeomorphism.

The reference refits a regularized clamped tracer model with moving-coordinate affine regressors as packets arrive. A robust axial fit initializes depth, then residuals and changes of scanner curvature update weights. The tissue optimizer combines smoothed adaptive updates with a low-dimensional relative displacement in material coordinates. It uses the measured correlation differentials to separate the two motions. Confidence uses the tracer residual distribution and a local estimate of nearby contamination. Damped inversion and a symmetric physical correction reduce errors in both directions. All estimates use only the public inputs.

## Recovery and controls

The Round 1 B report was read completely before edits. The old task and prior handoff are archived. The winning trial retained a trajectory. `r2/recover.py` applies its two writes, one substitution and subsequent patches from steps 11, 12, 34 and 51 to the archived starter. `r2/proof.py` compares the original Harbor result to the recovered code on the archived environment and verifier. The replay scored 1.0 on 107/107 checks. All block and regime summaries agree and the maximum absolute difference over 36 unrounded scores is below 1e−17. The hashes are in `r2/winner.json`. The exact same files run against the new contract. Translation-only tables and omission of confidence have published semantics.

The strong baseline jointly estimates affine scan parameters and clamped bulk displacement by robust nonlinear regression at every level, adapts smoothing at scan discontinuities, estimates confidence from channel-specific residual scales, follows the measured gradient with multi-scale adaptive compositional updates and performs symmetric inverse refinement. The decoupled ablation uses the reference scanner fit, confidence estimator and inverse, transferring tracer motion directly to tissue. The standalone control runs a separate volumetric Demons program on a small sanity input without installing the required extension. The nop keeps the starter. All control sources are under `a-controls/`.

## Calibration and validation

The first pilot exposed a missing zero-track inverse path. This was fixed before scored validation. A 120-pair pilot scored 167/167 on two panels, but under contention took 150.4 and 165.5 seconds, exceeding the 120 seconds allowed by the authoring runtime target. Three held-out margin cells were outside the target. The smaller design uses five blocks of twelve and six complementary exposure groups. This doubles the minimum group size relative to individual twelve-pair blocks. It preserves separate high-slip, high-attenuation and low-precision limits as well as the complementary acquisition conditions. The first 60-pair verification passed in 58.4 and 63.9 seconds, with several margins outside the desired band on the changed geometry panel. Those samples became calibration data. These exploratory results are retained in `r2/dev`, `r2/validation`, `r2/oracle` and `r2/fresh`.

The reference code and all measurement formulas were frozen before those runs. The final calibration uses the prior panels to estimate operating errors and checks the pooled limits against all three complementary partitions. For validation, microscope sizes and pitches are blocked across runs while every specimen seed changes. The generator redraws the tissue flow, matrix motion, detector geometry, fluorescence spectra, puncta, photometry, noise, positions, shadows and false links. Neither the reference nor a submission receives seeds. This tests new acquisitions at the same instrument settings. The target margin is an empirical property of the evaluated suites, not a guarantee for an arbitrary new instrument distribution.

The first replication at matched instrument settings is recorded in `r2/fresh3`. It passed 113/113 with margins up to 24.87%. Two limits were then reduced. The low-slip E ceiling went from 0.122043 to 0.120400 and high-slip B from 0.051451 to 0.050500. This makes that panel calibration evidence. The operational test uses seed base 1820310 and the new holdout uses 14378169. The source diff for the latter is exactly the seed base. `r2/final.sha256` records the frozen package. The five controls run in independent containers under the same operational test. `r2/rerun` rebuilds with the designated tag, replays the checks and removes that tag on exit. The per-run directories contain full unrounded scores, identity and replay differences, hard checks, CUDA events, peak RSS, allocation and binary rewards.

After observing variability on the first holdout I fixed two additional independent panels before running either one. The three held-out seed bases in order are 14378169, 23851041 and 34170321. Their grader digests are in `r2/validation.sha256`. No table entries or reference code changed between these runs. Each has exactly the same shape and pitch schedule, 60 independent pairs and identical measurement gates. Equal panel sizes mean the average of a given score over the three panels equals its value over the complete validation set.


## Final Docker results

All controls passed the interface, topology, identity, replay and resource checks. Their failures come from the scored measurements. The last column counts acquisition regimes with at least one failed ceiling, excluding the pooled test.

| Run | Reward | Checks passed | Wall s | 480 s / wall | Peak RSS GiB | CUDA GiB | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle4 | 1.0 | 113/113 | 48.984 | 9.80× | 1.863 | 0.2114 | 0 |
| fresh4 | 1.0 | 113/113 | 56.595 | 8.48× | 1.8546 | 0.2114 | 0 |
| fresh5 | 1.0 | 113/113 | 75.128 | 6.39× | 1.854 | 0.2114 | 0 |
| fresh6 | 1.0 | 113/113 | 97.732 | 4.91× | 1.8617 | 0.2114 | 0 |
| r1_winner | 0.0 | 71/113 | 56.956 | 8.43× | 1.9141 | 0.2114 | 6 |
| strong_competent_baseline | 0.0 | 78/113 | 52.103 | 9.21× | 1.8131 | 0.2114 | 6 |
| decoupled_or_static | 0.0 | 91/113 | 52.781 | 9.09× | 1.8454 | 0.2114 | 6 |
| standalone_bypass | 0.0 | 78/113 | 58.839 | 8.16× | 1.7383 | 0.2114 | 6 |
| nop | 0.0 | 78/113 | 61.130 | 7.85× | 1.739 | 0.2114 | 6 |

### Headroom across new acquisitions

All 42 individual cells met the 15–24% design target in development and on the last fresh panel. Over all 180 held-out pairs the 42 margins ranged from 17.50% to 22.10%. Each held-out panel independently passed all contract gates. The margin target did not hold in every individual panel. All the runs are included below.

* oracle4 ranged from 15.19% to 20.75%.
* fresh4 ranged from 11.53% to 22.42%. Outside the target band were high_slip_A (13.45%), high_slip_B (13.18%), high_slip_D (14.32%), strong_attenuation_A (11.53%), strong_attenuation_B (12.13%), strong_attenuation_D (13.92%), low_precision_B (11.79%).
* fresh5 ranged from 17.35% to 25.75%. Outside the target band were high_slip_E (25.75%), low_precision_A (24.07%).
* fresh6 ranged from 17.23% to 23.09%.

All 42 unrounded dev scores reproduced exactly across oracle3 and oracle4. Fresh-instance reverse replays had zero maximum difference. The starter and reference both passed the smoke. Analytic tests checked detector interpolation, volume, strain, confidence and the normalized cycle. Across development, true corner ratios ranged from 0.6726 to 1.8529 and the fraction of genuine links from 0.5765 to 0.6975. See `r2/smoke/run.log`. The Docker tag was removed after verification.

### Pooled scores

| Run | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| Limit | 0.0213940 | 0.0457530 | 0.1131720 | 0.0199670 | 0.1215140 | 0.0247710 |
| oracle4 | 0.0180391 | 0.0385695 | 0.0954039 | 0.0167535 | 0.0989439 | 0.0210073 |
| fresh4 | 0.0181767 | 0.0388684 | 0.0909949 | 0.0168412 | 0.0986345 | 0.0203897 |
| fresh5 | 0.0170839 | 0.0367389 | 0.0924224 | 0.0161720 | 0.0970146 | 0.0198675 |
| fresh6 | 0.0170924 | 0.0367161 | 0.0924191 | 0.0164023 | 0.1004696 | 0.0196870 |
| r1_winner | 0.1061898 | 0.1711187 | 0.2500000 | 0.0802070 | 0.2418514 | 0.1417338 |
| strong_competent_baseline | 0.0255314 | 0.0531454 | 0.1132149 | 0.0373114 | 0.1443562 | 0.0254150 |
| decoupled_or_static | 0.0650448 | 0.1302504 | 0.0954039 | 0.0412015 | 0.1192135 | 0.0210073 |
| standalone_bypass | 0.0963309 | 0.3518408 | 0.2500000 | 0.0800160 | 0.0000000 | 0.1925300 |
| nop | 0.0963309 | 0.3518408 | 0.2500000 | 0.0800160 | 0.0000000 | 0.1925300 |

### Failed measurements by exposure

| Control | Pooled | Low slip | High slip | Strong attenuation | Mild attenuation | High precision | Low precision |
|---|---|---|---|---|---|---|---|
| r1_winner | ABCDEF | ABCDEF | ABCDEF | ABCDEF | ABCDEF | ABCDEF | ABCDEF |
| strong_competent_baseline | ABCDEF | ABDE | ABCDEF | ABDEF | ABDE | ABCDE | ABDEF |
| decoupled_or_static | ABD | ABD | ABD | ABD | ABD | ABD | ABDE |
| standalone_bypass | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF |
| nop | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF |

Headroom is 100 × (1 − unrounded score / ceiling). Each cell below gives the score and percentage margin. All continuous measurements are upper bounds. Hardware budgets and hard per-call invariants are separate.

### oracle4

| Scope | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 0.0180391 (15.68%) | 0.0385695 (15.70%) | 0.0954039 (15.70%) | 0.0167535 (16.09%) | 0.0989439 (18.57%) | 0.0210073 (15.19%) |
| low_slip | 0.0175685 (15.70%) | 0.0366857 (15.70%) | 0.0880809 (17.08%) | 0.0160972 (17.67%) | 0.0962244 (20.08%) | 0.0199896 (15.70%) |
| high_slip | 0.0187449 (16.87%) | 0.0413951 (18.03%) | 0.1063885 (16.91%) | 0.0177380 (17.08%) | 0.1030232 (17.99%) | 0.0225338 (17.26%) |
| strong_attenuation | 0.0195364 (17.70%) | 0.0428646 (16.98%) | 0.1063899 (18.00%) | 0.0179604 (17.91%) | 0.0970287 (18.76%) | 0.0230447 (15.70%) |
| mild_attenuation | 0.0170409 (15.70%) | 0.0357061 (16.23%) | 0.0880800 (16.19%) | 0.0159489 (17.06%) | 0.1002208 (20.57%) | 0.0196490 (15.70%) |
| high_precision | 0.0167752 (15.70%) | 0.0347492 (15.70%) | 0.0847585 (16.72%) | 0.0160690 (16.04%) | 0.1022307 (19.32%) | 0.0186898 (15.98%) |
| low_precision | 0.0199349 (18.17%) | 0.0442999 (18.20%) | 0.1113721 (17.32%) | 0.0177804 (19.24%) | 0.0940138 (20.75%) | 0.0244835 (15.70%) |

### fresh4

| Scope | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 0.0181767 (15.04%) | 0.0388684 (15.05%) | 0.0909949 (19.60%) | 0.0168412 (15.65%) | 0.0986345 (18.83%) | 0.0203897 (17.69%) |
| low_slip | 0.0172834 (17.07%) | 0.0355508 (18.31%) | 0.0824158 (22.42%) | 0.0158488 (18.94%) | 0.0989703 (17.80%) | 0.0188353 (20.57%) |
| high_slip | 0.0195166 (13.45%) | 0.0438449 (13.18%) | 0.1038635 (18.88%) | 0.0183299 (14.32%) | 0.0981309 (21.89%) | 0.0227214 (16.58%) |
| strong_attenuation | 0.0210005 (11.53%) | 0.0453678 (12.13%) | 0.1015806 (21.70%) | 0.0188332 (13.92%) | 0.0940147 (21.28%) | 0.0226483 (17.15%) |
| mild_attenuation | 0.0162942 (19.40%) | 0.0345355 (18.97%) | 0.0839378 (20.13%) | 0.0155132 (19.33%) | 0.1017144 (19.39%) | 0.0188840 (18.98%) |
| high_precision | 0.0166064 (16.55%) | 0.0329343 (20.10%) | 0.0798118 (21.58%) | 0.0158436 (17.22%) | 0.1022392 (19.31%) | 0.0182196 (18.09%) |
| low_precision | 0.0205322 (15.72%) | 0.0477696 (11.79%) | 0.1077696 (20.00%) | 0.0183377 (16.70%) | 0.0932275 (21.41%) | 0.0236450 (18.59%) |

### fresh5

| Scope | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 0.0170839 (20.15%) | 0.0367389 (19.70%) | 0.0924224 (18.33%) | 0.0161720 (19.01%) | 0.0970146 (20.16%) | 0.0198675 (19.80%) |
| low_slip | 0.0170264 (18.30%) | 0.0352832 (18.92%) | 0.0847228 (20.24%) | 0.0159192 (18.58%) | 0.0995059 (17.35%) | 0.0191739 (19.14%) |
| high_slip | 0.0171702 (23.85%) | 0.0389226 (22.93%) | 0.1039717 (18.80%) | 0.0165512 (22.63%) | 0.0932776 (25.75%) | 0.0209079 (23.23%) |
| strong_attenuation | 0.0185961 (21.66%) | 0.0407996 (20.98%) | 0.1038343 (19.97%) | 0.0169532 (22.51%) | 0.0931128 (22.04%) | 0.0216014 (20.98%) |
| mild_attenuation | 0.0160758 (20.48%) | 0.0340318 (20.16%) | 0.0848144 (19.30%) | 0.0156512 (18.61%) | 0.0996158 (21.05%) | 0.0187116 (19.72%) |
| high_precision | 0.0161414 (18.88%) | 0.0331899 (19.48%) | 0.0817668 (19.66%) | 0.0157362 (17.78%) | 0.0969528 (23.48%) | 0.0180511 (18.85%) |
| low_precision | 0.0184976 (24.07%) | 0.0420624 (22.33%) | 0.1084056 (19.53%) | 0.0168257 (23.57%) | 0.0971074 (18.14%) | 0.0225922 (22.21%) |

### fresh6

| Scope | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 0.0170924 (20.11%) | 0.0367161 (19.75%) | 0.0924191 (18.34%) | 0.0164023 (17.85%) | 0.1004696 (17.32%) | 0.0196870 (20.52%) |
| low_slip | 0.0169101 (18.86%) | 0.0353007 (18.88%) | 0.0853127 (19.69%) | 0.0160750 (17.79%) | 0.0993305 (17.50%) | 0.0183107 (22.78%) |
| high_slip | 0.0173658 (22.99%) | 0.0388391 (23.09%) | 0.1030786 (19.49%) | 0.0168934 (21.03%) | 0.1021784 (18.67%) | 0.0217515 (20.14%) |
| strong_attenuation | 0.0184105 (22.44%) | 0.0404412 (21.68%) | 0.1022987 (21.15%) | 0.0172607 (21.11%) | 0.0988570 (17.23%) | 0.0217418 (20.47%) |
| mild_attenuation | 0.0162137 (19.79%) | 0.0342327 (19.68%) | 0.0858326 (18.33%) | 0.0158301 (17.68%) | 0.1015447 (19.52%) | 0.0183171 (21.42%) |
| high_precision | 0.0158355 (20.42%) | 0.0328226 (20.37%) | 0.0819236 (19.51%) | 0.0157864 (17.52%) | 0.1046335 (17.42%) | 0.0174912 (21.37%) |
| low_precision | 0.0189777 (22.10%) | 0.0425563 (21.42%) | 0.1081623 (19.71%) | 0.0173263 (21.30%) | 0.0942238 (20.57%) | 0.0229807 (20.87%) |
