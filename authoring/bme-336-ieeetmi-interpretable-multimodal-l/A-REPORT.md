# Role A acceptance record

## Scope and execution

The pinned code fits three-point scanner-to-reference similarities, inverse-warps stacks and masks frames. The paired acquisitions are synthetic follow-up exams with short-axis and four-chamber blood pools, atrial filling, ventricular contraction, septal displacement, myocardial thickness, papillary structures and extracardiac landmarks. Motion acts before row sampling in Fourier space. Unobserved lines, intershot phase ramps and thermal noise combine with uncertain detector locations. Within each family the four longitudinal change variables are stratified with independent random permutations and jitter. No hospital data or diagnostic validity is assumed.

The implementation retains reg_img_stack and mask_img_stack in environment/operators.py. The extension in preprocess_reg.py supplies one transform per phase and an additive image correction. The parent replays both upstream operators from the raw measured data, ignoring any claimed registered image. It independently joins views using the cleaned concatenation block and applies the paper's three mode products to the image error and prior change. The fixed orthonormal projection replaces fitting a cohort-specific basis. This tests registration and imaging biomarker preservation, not PAWP prediction, EHR feature selection or model training. See PROVENANCE.md for boundaries.

The reference uses robust landmark initialization, a multiscale Fourier residual fit with a shared rotation/scale block and time-varying translations, translation reacquisition, then alternating correction of the shared coordinate frame using peripheral structure and reconstruction of changing anatomy. The bilinear pull and scatter transpose support weighted normal equations with spatially varying change sensitivity, cyclic temporal regularity and outlier weights for phase-encode lines. The result depends on both motion and the measured complex data. The oracle emits additive residuals against the upstream warped stacks.

The parent streams only the specified acquisition arrays to a separate worker, reads fixed-size real output, checks finite values, bounded orientation-preserving geometry, correction and image ranges, then scores every study. The original operators are digest-checked. This is cooperative offline evaluation inside the Harbor main container, without a separate security sandbox.

## Mechanical replication

Private run.sh applies the requested image tag, CPU and thread limits, disabled network, auto-removal and a 3 GiB cgroup limit. The final dev key is 28471. Pose ceiling calibration deserves separate attention. The first validation cohort (391857) had a 0.137340 px worst-group loss, passing the original 0.150 px ceiling with 8.44% margin. Raising it to 0.163 px gave an excessive 30.15% margin on newly drawn cohort 815969. The final ceiling is 0.149 px. The latter cohort was unseen by the algorithm and contributed to the final threshold decision. Its first raw run used the looser ceiling, its second uses the final ceiling. The measured arrays are identical. Final independent replication used a third key 65973 generated after threshold lock, changing only KEY in the verifier. All tables below use that fresh cohort and the dev cohort under the final grader limits. Cohort 391857 still passes but has only 7.83% worst-pose margin under the final ceiling. The calibration did not change the numerical solver. Each run generates all 100 studies and evaluates 4,000 acquired frames. The two runs of each suite produced exactly equal per-family floating point metrics. Internal timeout 550 s, Harbor timeout 600 s. Timing below covers study generation, worker startup, inference and scoring. Container launch and interpreter imports precede the timer. Memory is cgroup memory.peak.

| Run | Reward | Seconds | MiB peak | Harbor factor |
|---|---:|---:|---:|---:|
| dev3 | 1.0 | 64.28 | 124.79 | 9.33× |
| dev4 | 1.0 | 51.75 | 125.14 | 11.59× |
| recheck | 1.0 | 65.69 | 124.46 | 9.13× |
| recheck2 | 1.0 | 49.73 | 125.30 | 12.06× |

## Thresholds and margins

Margin is 100 × (limit − observed) / limit. Worst denotes the maximum group mean separately on each axis. Hard format, physical and completion checks are binary and must all pass. All 100 studies passed those checks in each run. Discrete checks have no numerical slack.

| Lock | Metric | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Pose | 0.108 | 0.0865926 | 19.82% | 0.0888038 | 17.77% |
| Pooled | Intensity | 0.00945 | 0.0075430 | 20.18% | 0.0078038 | 17.42% |
| Pooled | Boundary | 0.017 | 0.0136504 | 19.70% | 0.0140977 | 17.07% |
| Pooled | Dynamics | 0.00695 | 0.0055754 | 19.78% | 0.0057169 | 17.74% |
| Pooled | Joint features | 0.294 | 0.2355060 | 19.90% | 0.2353281 | 19.96% |
| Worst | Pose | 0.149 | 0.1260073 | 15.43% | 0.1164407 | 21.85% |
| Worst | Intensity | 0.0117 | 0.0094498 | 19.23% | 0.0099029 | 15.36% |
| Worst | Boundary | 0.02065 | 0.0165432 | 19.89% | 0.0168306 | 18.50% |
| Worst | Dynamics | 0.0081 | 0.0064746 | 20.07% | 0.0068638 | 15.26% |
| Worst | Joint features | 0.332 | 0.2703248 | 18.58% | 0.2663316 | 19.78% |

## Controls

The untouched workspace and the standalone control use the same entry point. The latter installs the entire inverse solver beside the entry point, leaving the integrated module untouched. The static implementation estimates regularized, uncertainty-weighted landmark similarities and blends the two warped acquisitions with the prior. The strong solver uses a complete bilinear forward/adjoint pair, robust Gauss–Newton fitting of all phases within each repeat, and three rounds of line reweighting with edge-conditioned, temporally regularized conjugate gradients. It lacks joint refinement of pose against reconstructed anatomy. All controls are private under a-controls. The additional prior-only probe was exploratory and is excluded from the four controls.

| Control | Reward | Physical/schema checks | Pooled failures | Groups failing ≥2 |
|---|---:|---|---|---:|
| nop | 0.0 | fail | not scored | not scored |
| standalone_bypass | 0.0 | fail | not scored | not scored |
| decoupled_or_static | 0.0 | pass | Pose, Intensity, Boundary, Dynamics, Joint features | 10 |
| strong_competent_baseline | 0.0 | pass | Pose, Intensity, Boundary, Dynamics, Joint features | 7 |

Strong control misses two or more group ceilings in 7 groups. All figures below are displayed rounded. The JSON lines in logs contain full precision.

### Dev

| Group | Pose | Intensity | Boundary | Dynamics | Joint | Misses |
|---|---:|---:|---:|---:|---:|---|
| Irregular line phase | 0.0766338 | 0.0067228 | 0.0123060 | 0.0052012 | 0.2246333 | none |
| Respiratory step | 0.0804824 | 0.0073108 | 0.0131909 | 0.0055080 | 0.2294778 | none |
| Oblique exam | 0.0770907 | 0.0068362 | 0.0125425 | 0.0052626 | 0.2219765 | none |
| Sparse sampling | 0.0797396 | 0.0070266 | 0.0126110 | 0.0052412 | 0.2337814 | none |
| Frequent faulty reads | 0.0862310 | 0.0068335 | 0.0122767 | 0.0049030 | 0.2291073 | none |
| High noise | 0.0825220 | 0.0082051 | 0.0158305 | 0.0064011 | 0.2345310 | none |
| Large loading change | 0.0888495 | 0.0087005 | 0.0153760 | 0.0064746 | 0.2458312 | none |
| Midcycle fault burst | 0.0859762 | 0.0070808 | 0.0127616 | 0.0052521 | 0.2355092 | none |
| Detector outliers and jitter | 0.0823931 | 0.0072635 | 0.0130653 | 0.0052599 | 0.2298878 | none |
| Combined shift, burst and noise | 0.1260073 | 0.0094498 | 0.0165432 | 0.0062503 | 0.2703248 | none |
| Pooled | 0.0865926 | 0.0075430 | 0.0136504 | 0.0055754 | 0.2355060 | none |

### Fresh

| Group | Pose | Intensity | Boundary | Dynamics | Joint | Misses |
|---|---:|---:|---:|---:|---:|---|
| Irregular line phase | 0.0834154 | 0.0074532 | 0.0134888 | 0.0053190 | 0.2260477 | none |
| Respiratory step | 0.0723601 | 0.0070204 | 0.0127557 | 0.0052192 | 0.2101936 | none |
| Oblique exam | 0.0742452 | 0.0067540 | 0.0126962 | 0.0049964 | 0.2076690 | none |
| Sparse sampling | 0.0788223 | 0.0079011 | 0.0141804 | 0.0057991 | 0.2373940 | none |
| Frequent faulty reads | 0.0936218 | 0.0073005 | 0.0129167 | 0.0051289 | 0.2331261 | none |
| High noise | 0.0816638 | 0.0079469 | 0.0152860 | 0.0061638 | 0.2403788 | none |
| Large loading change | 0.1158107 | 0.0099029 | 0.0168306 | 0.0068638 | 0.2622638 | none |
| Midcycle fault burst | 0.0904854 | 0.0077824 | 0.0140738 | 0.0057970 | 0.2332222 | none |
| Detector outliers and jitter | 0.0811728 | 0.0067396 | 0.0122014 | 0.0051093 | 0.2366540 | none |
| Combined shift, burst and noise | 0.1164407 | 0.0092375 | 0.0165476 | 0.0067726 | 0.2663316 | none |
| Pooled | 0.0888038 | 0.0078038 | 0.0140977 | 0.0057169 | 0.2353281 | none |

### Static

| Group | Pose | Intensity | Boundary | Dynamics | Joint | Misses |
|---|---:|---:|---:|---:|---:|---|
| Irregular line phase | 0.4897561 | 0.0403885 | 0.0301233 | 0.0258931 | 1.2458315 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Respiratory step | 0.4973372 | 0.0456854 | 0.0334746 | 0.0272759 | 1.3909806 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Oblique exam | 0.4942717 | 0.0380822 | 0.0307755 | 0.0206276 | 1.2175219 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Sparse sampling | 0.4922903 | 0.0379528 | 0.0298908 | 0.0220755 | 1.1739016 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Frequent faulty reads | 0.4914465 | 0.0425932 | 0.0310327 | 0.0272399 | 1.3794871 | Pose, Intensity, Boundary, Dynamics, Joint features |
| High noise | 0.4909355 | 0.0369239 | 0.0305582 | 0.0232017 | 1.1541291 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Large loading change | 0.4946136 | 0.0461297 | 0.0358224 | 0.0258086 | 1.2002838 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Midcycle fault burst | 0.4914923 | 0.0396700 | 0.0303701 | 0.0242120 | 1.2376935 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Detector outliers and jitter | 0.4930857 | 0.0413921 | 0.0317380 | 0.0267604 | 1.2671762 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Combined shift, burst and noise | 0.4948905 | 0.0481060 | 0.0342852 | 0.0308051 | 1.3434581 | Pose, Intensity, Boundary, Dynamics, Joint features |
| Pooled | 0.4930119 | 0.0416924 | 0.0318071 | 0.0253900 | 1.2610463 | Pose, Intensity, Boundary, Dynamics, Joint features |

### Strong

| Group | Pose | Intensity | Boundary | Dynamics | Joint | Misses |
|---|---:|---:|---:|---:|---:|---|
| Irregular line phase | 0.2103165 | 0.0095806 | 0.0155287 | 0.0064872 | 0.3282327 | Pose |
| Respiratory step | 0.2254753 | 0.0103522 | 0.0163680 | 0.0065690 | 0.3373676 | Pose, Joint features |
| Oblique exam | 0.2027747 | 0.0097984 | 0.0161077 | 0.0066471 | 0.3186933 | Pose |
| Sparse sampling | 0.2048757 | 0.0099055 | 0.0159503 | 0.0065036 | 0.3275461 | Pose |
| Frequent faulty reads | 0.2235568 | 0.0099374 | 0.0156578 | 0.0062308 | 0.3396362 | Pose, Joint features |
| High noise | 0.1985491 | 0.0115339 | 0.0208505 | 0.0091471 | 0.3395157 | Pose, Boundary, Dynamics, Joint features |
| Large loading change | 0.2569394 | 0.0125713 | 0.0195257 | 0.0077613 | 0.3486498 | Pose, Intensity, Joint features |
| Midcycle fault burst | 0.2223499 | 0.0101657 | 0.0162755 | 0.0065386 | 0.3431784 | Pose, Joint features |
| Detector outliers and jitter | 0.2249798 | 0.0102625 | 0.0163509 | 0.0065351 | 0.3371060 | Pose, Joint features |
| Combined shift, burst and noise | 0.2751548 | 0.0129381 | 0.0204983 | 0.0081067 | 0.3851993 | Pose, Intensity, Dynamics, Joint features |
| Pooled | 0.2244972 | 0.0107046 | 0.0173113 | 0.0070526 | 0.3405125 | Pose, Intensity, Boundary, Dynamics, Joint features |
