# Role A repair verification

## System and repair

The read-only checkout and its contribution are mapped in PROVENANCE.md. This benchmark isolates the temporal block and confidence-based memory from the trained network. It uses no foundation weights or patient data. The ARM64 imaging base runs the small fixed PyTorch operators on CPU with zero GPU allocation.

The immutable stream consumes 33 acquisitions per study. Its convolution acts on the preceding and current frame. The resulting brightness and temporal change enter the decoder's normal-flow estimate. Image cosine and sigmoid confidence enter a stable top-three read. The paired contour and position gather supplies the opening anatomy, recent motion and a third motion or recurrent-phase observation. The full bank evaluates normalized contour similarities before the policy scores redundant or stale entries. The write still goes through the upstream incumbent comparison and paired removal and append. A separate executable cannot provide contours. Role B's instrumented probe counted 33 temporal forwards, 32 reads and 33 updates per study. Its pure-hook, study isolation, one-frame pipe, resource and hard geometry checks passed.

Three changes address the independent failure report.

1. Each ray has a fitted receive-field slope. Local angular estimates set the intensity priors on each frame. Asymmetric robust residual weights and a separate intraluminal signal check limit the influence of dark papillary tissue.
2. Outer initialization uses gradient magnitude. The two blurred tissue boundaries have independent fitted contrasts, including signed exterior contrast. A local window and free exterior slope reduce the influence of unrelated distant anatomy. There is no assumed distance to a further tissue boundary or fixed vector of tissue levels.
3. A periodic joint solve penalizes angular variation of the relative displacement. Its spatial operator removes the mean. Low exterior SNR increases the temporal weight of a moving forecast that combines the stored contours with a clipped proposal innovation. The mean wall mode remains data dependent. At each step a soft limit on isolated departures from the median relative displacement reduces capture by a second bright rim. A circular Lipschitz envelope preserves nesting, radial limits and angular continuity after float32 conversion.

## Original counterexamples

Mean signed errors in millimetres over frames 1–32 and 48 rays. The original column comes from B-REPORT.md. The repaired measurements in repair/regress.log use the original independent renderer and the final decoder.

|Study|Surface|Original|Repaired|
|---|---|---:|---:|
|R00 S4|inner|+0.539|+0.0916|
|R00 S2|outer|−0.756|+0.0248|
|R00 S7|outer|−0.444|+0.0085|
|R00 S9|outer|−0.712|−0.0344|

Eight additional independent analytic cines isolate the reported failure modes. They cross receive slopes of ±0.22 per 24 mm with wall-area changes of ±10% and two exterior polarity patterns. A further transition moves between 3.5 and 8.5 mm outside the wall. Despite lagged and biased hints, the largest absolute signed mean error was 0.103 mm on the inner surface and 0.096 mm on the outer surface. At peak contraction the predicted area change had the right sign in all eight cases and differed by at most 1.73 percentage points. These are diagnostic checks, separate from the reward. See repair/mechanism.py and repair/mechanism.log.

## Calibration and controls on information flow

The independent 89 checks, 120 studies, 12 regimes, 33-frame clock, geometry, reduction order, worker, probes, input generator and source references are preserved. In tests/verify.py only the three dictionaries of numeric ceilings changed. Each new ceiling is stricter. CONTRACT.md publishes the same values and clarifies signal polarity, area change, reference precision and history gaps. The full original verifier is preserved privately in repair/previous. The complete task tree passed audit.py, with nine public SHA-256 digests recorded in PUBLIC-HANDOFF.md.

The independent suite is now the development reference. The original limits gave the repaired system excess headroom. Calibration used the original studies and a seed 151558 rerender. After the initial solver freeze, the first additional validation draw, seed 1776802760, gave 28.37% tail and 31.78% wall-area headroom under the first revision. It is included in calibration and excluded from the final holdout. Logs and initial thresholds are in repair/first-lock. The initial solver stayed fixed for all ten draws in the calibration and regression record.

Three further calibration runs used hash words two through four. All 89 checks passed on each. The tightest wall-area guard left only 4.12% on one high-noise draw, while one pooled cavity margin reached 28.03%. The third revision allowed more measurement variation in the noncompound regime guards for wall area and Dice, tightened the pooled cavity lock and adjusted the other individual limits. All remain stricter than the original blind protocol. The three calibration draws and thresholds remain in repair/second-lock. They do not count toward final generalization.

The fifth through seventh draws passed every test but revealed strong variation in high-noise wall area. In repair/third-lock that regime left just 6.60% on one draw and a different draw had pooled wall-area headroom of 30.59%. The next revision tightened pooled wall area, Dice and tail distance. The per-regime ceilings accommodate the range of observed difficulties. Each calibration draw used to set any limit is identified below.

Words eight through ten of the initial decoder and bank digests gave two passes and one failure. Both repeats for seed 3656117 measured a wall-area loss of 0.049269 on R08, over the 0.045 guard. The decoder relied too heavily on the motion forecast where the external signal changed sign across sectors. I changed its confidence estimate to give complementary transitions of opposite polarity more weight. The same offset in myocardial intensity cannot explain those transitions together. This reduced R08 wall-area loss to 0.027827 under the unchanged ceiling. The two full verifier reruns of this regression passed. The implementation and original failing runs are in repair/fourth-lock. A comparison of the two implementations is available in repair/blur-old.log and repair/blur-new.log.

A subsequent validation with the first three digest words of the modified decoder passed two draws. On seed 1236516302 a second bright interface pulled the outer contour outward in two studies. Both runs failed only R02 tail distance at 0.822399 mm. The final median-centered update reduced the error to 0.673793 mm without changing the limits. The R03 regional-motion check was unchanged in the paired diagnostic. See repair/before-barrier and repair/interface-{old,new}.log. These draws also count as development data.

The first three consecutive 32-bit words of the final adapter digest produced three more draws. Each passed twice. With pooled wall area at 0.0218 one reached 30.54% headroom. I tightened that one ceiling to 0.0199 and rebuilt the image. Those draws are now calibration data in repair/wall-review. The decoder has remained byte-identical since that test. The final holdout uses the next consecutive 32-bit word of the same digest, reserved until the new threshold was fixed. Each draw rerenders all 120 studies and all five edge challenges. The edge seed advances by 598 as in the original renderer. The private runner replaces only the two seed defaults via a read-only Docker mount. Each repeat starts with a fresh workspace. No cross-seed averaging enters acceptance.

## Docker results

The prescribed development tag was built from environment/Dockerfile. All manual runs use two CPUs, the four thread caps at two, no network, automatic removal, read-only tests and solution mounts and a 3 GiB cgroup cap. The clock covers generation, worker execution and scoring. The memory column uses cgroup memory.peak. The independent RSS check is separate. The budget is 600 seconds.

|Suite|Master seed|Run|Reward|Cases|Seconds|Timeout factor|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|reference|20260401|1|1.0|89/89|86.905|6.90×|389.3|
|reference|20260401|2|1.0|89/89|76.274|7.87×|389.2|
|unseen|4135613657|1|1.0|89/89|89.356|6.71×|389.8|
|unseen|4135613657|2|1.0|89/89|75.669|7.93×|389.3|

Largest worker peak RSS across the four runs was 562.4 MiB. The final image ID is recorded in repair/build.log.

Within each pair all 60 regime means and all five pooled means match exactly. Each run covers 3,840 scored frames. All integration and geometry checks passed with zero allowed failures. The engine stores at most eight entries and reads at most three. The fixed-source and replay probes test the documented execution path. They provide no general security guarantee.

## Continuous losses

Headroom is 100 × (1 − loss / ceiling). The binding regime for each metric has the largest loss-to-ceiling ratio, including the separate compound ceiling.

|Metric|Pooled ceiling|Development|Unseen|
|---|---:|---:|---:|
|wall_dice|0.02285|0.0180957 (20.81%)|0.0178165 (22.03%)|
|tail_mm|0.51|0.4063571 (20.32%)|0.3925665 (23.03%)|
|cavity_area|0.008|0.0064900 (18.87%)|0.0064503 (19.37%)|
|wall_area|0.0199|0.0165995 (16.59%)|0.0158356 (20.42%)|
|motion_mm|0.127|0.1011813 (20.33%)|0.1012138 (20.30%)|

|Tightest regime|Development|Unseen|
|---|---:|---:|
|wall_dice|R11 (18.70%)|R11 (25.78%)|
|tail_mm|R11 (21.36%)|R03 (25.05%)|
|cavity_area|R01 (18.67%)|R08 (20.98%)|
|wall_area|R11 (19.07%)|R08 (40.54%)|
|motion_mm|R08 (19.65%)|R08 (20.37%)|

All five pooled criteria fall in the target band on both draws. On the unseen draw the pooled wall-area limit binds more tightly than the per-regime safeguards. Even the closest wall-area safeguard on that draw has 40.54% headroom. The closest wall-area guards on development and the bright-interface regression leave 19.07% and 25.65% respectively. These individual regime margins vary with anatomy and acquisition. The 15–24% calibration applies to the five pooled losses.

## Calibration record

For transparency, the following table uses ten initial decoder draws, three draws after the polarity correction and three calibration draws with the final decoder. It computes margins against the shipped ceilings. It uses the saved unrounded losses. The independent results above are separate.

|Calibration seed|Wall Dice|Tail|Cavity area|Wall area|Motion|
|---|---:|---:|---:|---:|---:|
|1776802760|23.27%|24.86%|14.66%|18.41%|20.99%|
|2588965979|20.15%|20.20%|25.33%|12.31%|21.07%|
|32065375|19.15%|20.49%|20.06%|10.98%|22.14%|
|884828686|20.51%|22.58%|21.07%|14.39%|21.90%|
|2337541740|19.62%|18.54%|23.60%|12.29%|21.55%|
|185258115|23.83%|25.90%|18.84%|22.05%|20.61%|
|3151487067|20.56%|23.08%|20.80%|11.65%|20.09%|
|4291226740|21.45%|21.61%|19.49%|11.88%|19.66%|
|3656117|18.44%|21.07%|22.64%|6.12%|20.88%|
|2076928583|24.85%|25.48%|22.54%|19.82%|21.63%|
|1236516302 (second decoder)|19.56%|16.79%|17.02%|13.94%|21.23%|
|3728228800 (second decoder)|21.66%|22.34%|24.65%|19.23%|21.75%|
|3946118448 (second decoder)|22.48%|22.42%|18.87%|15.99%|20.35%|
|2180426261 (final decoder)|21.60%|22.63%|22.87%|20.90%|20.98%|
|2319883159 (final decoder)|21.81%|22.49%|22.88%|20.42%|19.64%|
|1580031396 (final decoder)|21.79%|20.20%|22.73%|23.91%|20.26%|

The earlier four-way calibration ran alongside other containers on the shared host and took 94.74–133.32 seconds. Some runs exceeded 120 seconds. The development and unseen pairs above use lower concurrency. Each container has the same two-CPU limit.

## Full regression on the two previously failed draws

Seed 3656117 scored 89/89 twice. Final R08 wall area loss was 0.027827. The regression runs span the last pooled wall-area tightening. All losses clear both sets of limits. Pooled losses in contract order were 0.0172081 / 0.3793749 / 0.0061192 / 0.0151982 / 0.1010423. Seed 1236516302 scored 89/89 with R02 tail distance 0.673793 mm. Pooled losses were 0.0180893 / 0.4120009 / 0.0066254 / 0.0165189 / 0.1000304.

## Negative controls

The untouched workspace and separate standalone tracker leave the upstream decoder unimplemented. The static control smooths proposal-guided gradient detections independently. During control development I corrected the static control's angular projection and constrained the outer search in the strong control to avoid reusing the lumen edge. The strengthened baseline uses the same phase and confidence bank, temporal optical flow, multiscale subpixel edge posteriors, bidirectional outer contrast, a moving wall-thickness prior, a coupled periodic 96-variable solve and the same geometry protection. The two implemented controls must pass integration, causality and hard geometry before their quantitative failures count.

Entries follow the order Dice loss, tail mm, cavity area, wall area and motion mm/frame.

|Control|Reward|Cases passed|Pooled values|Pooled misses|Regimes missing ≥2|
|---|---:|---:|---|---:|---:|
|nop|0.0|3/89|no decoder output|—|—|
|standalone_bypass|0.0|3/89|no decoder output|—|—|
|decoupled_or_static|0.0|24/89|0.1421609 / 3.6066977 / 0.0242284 / 0.2050191 / 0.5688649|5|12|
|strong_competent_baseline|0.0|60/89|0.0346656 / 0.6793498 / 0.0104452 / 0.0554842 / 0.1453561|5|8|

|Regime|Oracle losses|Strong control losses|Control missed axes|
|---|---|---|---|
|R00|0.0146278 / 0.2888651 / 0.0060737 / 0.0143410 / 0.0948945|0.0325461 / 0.5953924 / 0.0096576 / 0.0550684 / 0.1377707|wall_area|
|R01|0.0146443 / 0.3093588 / 0.0089462 / 0.0111656 / 0.0952277|0.0320560 / 0.5964269 / 0.0105717 / 0.0527584 / 0.1399376|wall_area|
|R02|0.0164157 / 0.4271868 / 0.0054997 / 0.0176371 / 0.0955033|0.0316525 / 0.6457671 / 0.0118577 / 0.0513665 / 0.1376109|cavity_area, wall_area|
|R03|0.0236459 / 0.5566137 / 0.0065489 / 0.0128141 / 0.1028173|0.0325519 / 0.6412153 / 0.0063242 / 0.0415657 / 0.1330204|none|
|R04|0.0146772 / 0.3211033 / 0.0052471 / 0.0129261 / 0.0950514|0.0350807 / 0.6765451 / 0.0116765 / 0.0604716 / 0.1388239|wall_dice, cavity_area, wall_area|
|R05|0.0138352 / 0.2674407 / 0.0050784 / 0.0135084 / 0.0960157|0.0283812 / 0.5312740 / 0.0093839 / 0.0453513 / 0.1358870|wall_area|
|R06|0.0170954 / 0.3857962 / 0.0076694 / 0.0117959 / 0.1004942|0.0355316 / 0.7198150 / 0.0085682 / 0.0577082 / 0.1449845|wall_dice, wall_area|
|R07|0.0136368 / 0.3022771 / 0.0057442 / 0.0125298 / 0.0786614|0.0332985 / 0.6608117 / 0.0102740 / 0.0579532 / 0.1163483|wall_dice, wall_area|
|R08|0.0204586 / 0.4464042 / 0.0074959 / 0.0238771 / 0.1390063|0.0403097 / 0.7998720 / 0.0123487 / 0.0636884 / 0.2108760|wall_dice, tail_mm, cavity_area, wall_area, motion_mm|
|R09|0.0153927 / 0.3157270 / 0.0060408 / 0.0161200 / 0.1031050|0.0344287 / 0.6319129 / 0.0128861 / 0.0592953 / 0.1463553|wall_dice, cavity_area, wall_area|
|R10|0.0145099 / 0.3117972 / 0.0040445 / 0.0136342 / 0.0915281|0.0336801 / 0.6770904 / 0.0096504 / 0.0555661 / 0.1380520|wall_dice, wall_area|
|R11|0.0382088 / 0.9437154 / 0.0094918 / 0.0388447 / 0.1218714|0.0464706 / 0.9760748 / 0.0121438 / 0.0650176 / 0.1646066|wall_area, motion_mm|

## Earlier phantom as a separate regression

The old Role A grader was absent after the independent verification. I recovered its phantom source from the original authoring event log into repair/legacy.py. The private legacy-run script runs the real stream and the current geometry and scoring functions. It tests the two historical draws separately from the independent verifier. Both runs agree exactly on the losses. These acquisitions include a different noise, wall-thickness, secondary interface and motion distribution. The table uses the original development thresholds, with no change to them.

|Historical seed|Pooled losses|Pooled headroom|Regime checks passed|
|---|---|---|---:|
|372401|0.0613936 / 1.1074465 / 0.0136325 / 0.0528449 / 0.2323632|19.22% / 18.57% / 10.90% / 13.37% / 21.76%|60/60|
|99047823|0.0596604 / 1.0577282 / 0.0133379 / 0.0498710 / 0.2301677|21.50% / 22.23% / 12.82% / 18.24% / 22.50%|60/60|

The earlier acquisitions pass their historical gates, with narrower margins on some axes. They would fail the tighter independent-suite thresholds. The headroom estimate applies to the independently authored acquisition mix. Replacing that mix requires new blind calibration.

## Reproduction

Build the mandated tag from the task environment, then run repair/repeat, repair/extra, `./run oracle 1236516302 bright` and repair/controls from this private authoring tree. Save the outputs of repair/regress and repair/mechanism-run to repair/regress.log and repair/mechanism.log. Run `repair/legacy-run 372401 99047823` twice with output in repair/legacy-1.log and repair/legacy-2.log. The pairwise metric comparison and report generation use report.py. The immutable solution, renderer, verifier and contract digests are in repair/frozen.sha256. The isolated verification runs are Docker executions of tests/test.sh. No new native Harbor result or frontier-agent trial is claimed here. B-REPORT.md and B-STATUS.json preserve the earlier blind verdict for the next reviewer.
