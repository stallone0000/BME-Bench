# Independent verification of multimodal pulse recovery

**Decision — needs_a_repair.** The independent classical control earned 1.0. It failed zero axes and zero regimes. Three of four negative controls were rejected. The frozen workload does not establish the required discrimination. No thresholds or fixtures were changed after scoring.

## Scope and independence

All ten public hashes matched the handoff. Public text, filenames and binary inspection revealed no provenance leak. The authorized imaging base retains root. The task specifies CPU and zero GPUs. The synthetic acquisition stage feeds the actual reduced-width dual encoder, attention and skip decoder through the supplied upstream dataset operations. This is an inference task. No generic fitting step is involved.

The pre-existing tests were moved unread to b-controls/unread-original. The replacement suite was frozen in b-controls/freeze.sha256 before oracle access and rechecked after the runs. Calibration used only the public decoder on clean signals. The private controls run with bash b-controls/run.sh after building b102-check from the task environment. Harbor artifacts are under synth/b-verify-jobs in the task's oracle and nop job directories.

## Workload and checks

Independent seeded generators use 17203 and 854913 with regime and record indices. Five records per regime cover rest, slower and faster rates, respiratory modulation, alternating amplitudes, wrist motion, face motion, illumination switching, prolonged wrist loss, prolonged face loss, overlapping gaps, and reversing clock drift reaching both offset endpoints. Each includes signed mixtures, spatial interference, heteroscedastic noise, correlated bursts, dropout and event quantization. The target is standardized before deriving the exact wrist difference and blurred, time-warped face samples.

An unprivileged process receives only observations in shuffled order and one replay. It invokes both required methods. The judge checks frozen file hashes and existing method syntax trees, validates shapes, finiteness and offset range, and runs the independent decoder. The 140 checks comprise execution, exact replay, 60 record integrity checks and 78 mean error checks. Execution failure short-circuits scoring. Malformed outputs fail. No undocumented malformed sensor inputs are required. RSS is sampled across the process group every 40 ms, so very short spikes can escape detection and shared pages can be counted twice. Isolation assumes the contractual restriction on accessing other processes. No external data or network is needed.

## Results

| Run | Passed | Failed | Reward | Verifier seconds | Harbor exceptions |
|---|---:|---:|---:|---:|---:|
| Harbor oracle | 140 | 0 | 1.0 | 6.524663 | 0 |
| Harbor nop | 0 | 1 | 0.0 | 2.761806 | 0 |
| Docker nop | 0 | 1 | 0.0 | — | — |
| Standalone bypass | 0 | 1 | 0.0 | — | — |
| Static demixing | 75 | 65 | 0.0 | — | — |
| Strong classical | 140 | 0 | 1.0 | — | — |

The 600 s verifier allocation exceeds four times 6.524663 s. Oracle candidate execution took 4.553776 s of 570 s and peaked at 618991616 sampled bytes of 3221225472. The standalone program compiled but left both hooks absent. The static control applied pseudoinverse demixing with zero drift. The strong control applied robust weighted regression, bounded soft-L1 registration on multiscale increments and sparse joint reconstruction with a third-difference penalty. It used no decoder tuning or hidden labels.

## Continuous limits

Headroom is 100 × (1 − oracle / limit). Values below use the unrounded results. Timing and registration are in ms.

| Check | Oracle | Strong | Limit | Oracle headroom |
|---|---:|---:|---:|---:|
| max absolute pulse | 2.4707561694020503 | 2.4808830586577058 | 3.65 | 32.31% |
| max absolute change | 0.6107510465439749 | 0.6122378296531318 | 0.92 | 33.61% |
| pooled_wave | 0.0679261377903764 | 0.07355825004016828 | 0.112 | 39.35% |
| pooled_slope | 0.019952782617051246 | 0.0204491706959868 | 0.0285 | 29.99% |
| pooled_spectrum | 0.035301969591421914 | 0.03927128802753667 | 0.065 | 45.69% |
| pooled_timing | 1.5033461907943102 | 1.5428277861969586 | 2.52 | 40.34% |
| pooled_registration | 0.8491191907500977 | 1.3645041537079792 | 3.45 | 75.39% |
| pooled_rebound | 0.029556385298063217 | 0.030159724076352125 | 0.074 | 60.06% |
| rest_wave | 0.0665086432442655 | 0.07850597932236325 | 0.154 | 56.81% |
| rest_slope | 0.019626729474712595 | 0.020284263050553024 | 0.042 | 53.27% |
| rest_spectrum | 0.037198331668692505 | 0.04274867546012828 | 0.093 | 60.00% |
| rest_timing | 1.1134044260979246 | 1.3094828574704735 | 4.1 | 72.84% |
| rest_registration | 0.5673192513385563 | 1.0824468268222578 | 4.55 | 87.53% |
| rest_rebound | 0.029835172412284568 | 0.030701814926550948 | 0.118 | 74.72% |
| brady_wave | 0.07863710639575555 | 0.08194130346958559 | 0.154 | 48.94% |
| brady_slope | 0.018966515595411924 | 0.019260163943938348 | 0.042 | 54.84% |
| brady_spectrum | 0.04805790774425146 | 0.050163460315949995 | 0.093 | 48.32% |
| brady_timing | 2.4761904761904763 | 2.253968253968254 | 4.1 | 39.61% |
| brady_registration | 0.8898044524288131 | 1.8663164176241547 | 4.55 | 80.44% |
| brady_rebound | 0.03644199224050826 | 0.0353800085886848 | 0.118 | 69.12% |
| tachy_wave | 0.0591417774981756 | 0.06106901342568879 | 0.154 | 61.60% |
| tachy_slope | 0.021530055571060327 | 0.021584089628628858 | 0.042 | 48.74% |
| tachy_spectrum | 0.025217040812258167 | 0.026609081492973374 | 0.093 | 72.88% |
| tachy_timing | 0.8514492753623187 | 0.9903381642512077 | 4.1 | 79.23% |
| tachy_registration | 0.6484517366744725 | 1.336821294536446 | 4.55 | 85.75% |
| tachy_rebound | 0.017956214614894335 | 0.019538756505143508 | 0.118 | 84.78% |
| respiratory_wave | 0.07470813342107176 | 0.0792390559460983 | 0.154 | 51.49% |
| respiratory_slope | 0.019540170368041794 | 0.019856988991189917 | 0.042 | 53.48% |
| respiratory_spectrum | 0.03996710189954697 | 0.04175551250078548 | 0.093 | 57.02% |
| respiratory_timing | 2.257195275771127 | 2.8333906662080035 | 4.1 | 44.95% |
| respiratory_registration | 0.7082421306613413 | 0.8439419900274174 | 4.55 | 84.43% |
| respiratory_rebound | 0.03137314062543563 | 0.03035555788667288 | 0.118 | 73.41% |
| alternating_wave | 0.06958837816060714 | 0.0705070420184508 | 0.154 | 54.81% |
| alternating_slope | 0.019908284013537326 | 0.02016558723652016 | 0.042 | 52.60% |
| alternating_spectrum | 0.035530445800366364 | 0.037387362825900425 | 0.093 | 61.80% |
| alternating_timing | 1.053606237816764 | 1.053606237816764 | 4.1 | 74.30% |
| alternating_registration | 0.6490261000783426 | 0.8888775369869935 | 4.55 | 85.74% |
| alternating_rebound | 0.03373311946654955 | 0.034162776191326114 | 0.118 | 71.41% |
| wrist_motion_wave | 0.06270552394446915 | 0.06364901841888845 | 0.154 | 59.28% |
| wrist_motion_slope | 0.020120174722636743 | 0.020498384958671966 | 0.042 | 52.09% |
| wrist_motion_spectrum | 0.03080487878636982 | 0.03455726482358716 | 0.093 | 66.88% |
| wrist_motion_timing | 1.009607351712615 | 1.0281258702311333 | 4.1 | 75.38% |
| wrist_motion_registration | 0.6759714658884762 | 1.334340702682486 | 4.55 | 85.14% |
| wrist_motion_rebound | 0.02785121522344199 | 0.03033943574833122 | 0.118 | 76.40% |
| face_motion_wave | 0.06887416301256218 | 0.0809077744997571 | 0.154 | 55.28% |
| face_motion_slope | 0.019678452964702383 | 0.020478908983336357 | 0.042 | 53.15% |
| face_motion_spectrum | 0.0371247539348342 | 0.0459305372598009 | 0.093 | 60.08% |
| face_motion_timing | 2.0490769407178075 | 2.018690517142529 | 4.1 | 50.02% |
| face_motion_registration | 1.6678644430840055 | 1.9549006271648626 | 4.55 | 63.34% |
| face_motion_rebound | 0.02766480158701805 | 0.026986668957797878 | 0.118 | 76.56% |
| flicker_wave | 0.0623099865254174 | 0.0655848064642869 | 0.154 | 59.54% |
| flicker_slope | 0.020875740579495428 | 0.021019084039065456 | 0.042 | 50.30% |
| flicker_spectrum | 0.029960505062167804 | 0.03313533936367308 | 0.093 | 67.78% |
| flicker_timing | 0.6428571428571429 | 0.6356421356421357 | 4.1 | 84.32% |
| flicker_registration | 0.6307710658392689 | 1.1234825336190024 | 4.55 | 86.14% |
| flicker_rebound | 0.026954513634314663 | 0.02789702047459309 | 0.118 | 77.16% |
| wrist_loss_wave | 0.06623860496813336 | 0.07838939567078425 | 0.154 | 56.99% |
| wrist_loss_slope | 0.019938961484716727 | 0.021620672466630887 | 0.042 | 52.53% |
| wrist_loss_spectrum | 0.03182178248376038 | 0.0368146205550262 | 0.093 | 65.78% |
| wrist_loss_timing | 1.8859649122807016 | 1.7192982456140349 | 4.1 | 54.00% |
| wrist_loss_registration | 0.950951287651241 | 1.9056929397673819 | 4.55 | 79.10% |
| wrist_loss_rebound | 0.029988180810441932 | 0.029924060263331564 | 0.118 | 74.59% |
| face_loss_wave | 0.06886780129529077 | 0.07725686275431055 | 0.154 | 55.28% |
| face_loss_slope | 0.019445651187123447 | 0.020114596584297716 | 0.042 | 53.70% |
| face_loss_spectrum | 0.04087872181947004 | 0.04818266705557459 | 0.093 | 56.04% |
| face_loss_timing | 1.8014705882352942 | 1.6053921568627452 | 4.1 | 56.06% |
| face_loss_registration | 1.3131155270846482 | 1.9269051406168463 | 4.55 | 71.14% |
| face_loss_rebound | 0.03505647042280005 | 0.03748259021585677 | 0.118 | 70.29% |
| simultaneous_wave | 0.0741827194723911 | 0.07981526284641237 | 0.154 | 51.83% |
| simultaneous_slope | 0.019701818357957066 | 0.020104542849408855 | 0.042 | 53.09% |
| simultaneous_spectrum | 0.036058511849443795 | 0.04017141866434945 | 0.093 | 61.23% |
| simultaneous_timing | 0.7309941520467836 | 0.7309941520467835 | 4.1 | 82.17% |
| simultaneous_registration | 0.8140785591797627 | 0.8775792538250531 | 4.55 | 82.11% |
| simultaneous_rebound | 0.03095295269848446 | 0.032546807283891664 | 0.118 | 73.77% |
| reversals_wave | 0.06335081554637749 | 0.06583348564539296 | 0.154 | 58.86% |
| reversals_slope | 0.02010083708521922 | 0.02040276561960009 | 0.042 | 52.14% |
| reversals_spectrum | 0.03100365323590144 | 0.03379951601269112 | 0.093 | 66.66% |
| reversals_timing | 2.1683375104427736 | 2.33500417710944 | 4.1 | 47.11% |
| reversals_registration | 0.673834269092238 | 1.2327445808228432 | 4.55 | 85.19% |
| reversals_rebound | 0.02686884984058515 | 0.026601191874045117 | 0.118 | 77.23% |

## Repair recommendation

Revisit the acquisition difficulty and public limits together. In particular the incremental registration control already handles the full offset range. Test stronger time-correlated contamination and less redundant spatial calibration against both implementations while maintaining identifiable measurements and the required oracle margins. Preserve the successful control for the next blind round.
