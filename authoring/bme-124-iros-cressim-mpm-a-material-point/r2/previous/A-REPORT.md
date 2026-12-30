# Role A Round 1 · suturing under irreversible payout

## Decision and evidence

The rebuilt Round 0 submission scored 1.0 on the archived task and 0.0 here. Its three files compiled unchanged. The observer rejected all twelve midpoint runs at the tensile balance check (exit 43). Both development and fresh panels gave the oracle 91/91 twice, with identical case records within each pair. The 42 binding errors on each panel leave 17.13% to 21.85% headroom across both panels. The slowest full verifier interval of 57.730 s leaves 10.05× against the internal 580 s timeout and 10.39× against the 600 s task budget.

I read the full B review before editing. The archived task, prior role reviews and native Round 0 receipts are historical. This round uses the required arm64 Docker image and test entry point directly. No new Harbor or independent Role B result is claimed.

## Physical system

The source pin, paper mappings and synthetic additions are recorded in PROVENANCE.md. The 512-particle, 16³ CPU host still calls the extracted finite-strain stress, affine scatter, arc and polyline geometry, angular reaction and gather routines. The two elastic limbs now share a yielding take-up clutch. Payout can only increase. It changes the extension of both limbs, including a slack limb, across subsequent frames. Each attachment acts at a different lever arm on the driven span. Both rigid twists, the tissue impulses, tensile impulses and yield state must agree within the same step. The observer reconstructs force and moment balance and checks the axial and transverse response, unilateral spring law and discrete energy inequality during identification as well as replay. The host enforces positive particle volume and an interior stencil. Calibration is offline. The hard physical constraints apply to every simulation.

The truth generator assembles the rigid system for each possible taut set and payout branch. The oracle instead eliminates contact site velocities, factors the rigid equations, and computes a two-limb compliance. It resolves slack and payout in those two coordinates. The returned tissue impulses are applied through the existing MLS transfers. The midpoint test includes every raw row, tension, payout, determinant extrema, final position and final deformation gradient. All twelve target replays on each panel exhibit both slack and release. There are 4–45 release frames and 1–43 frames with a slack limb per replay. Across both panels, target volume ratios span 0.93548–1.07031.

The bandwidth controller switches within acquisition. A single row can confound a coefficient change with exposure lag. The filter continues through sensor loss and uses its own previous state when the schedules wrap. The oracle compares alternative histories, profiles exposure under competing fault hypotheses and updates a robust joint fit of timing, drift, marker registration and specimen properties. The mapper receives only calibration data. On 24 separate fit diagnostics every bank bit was recovered. Phase RMS ranged from 0.00000827 to 0.00001966 frames. Extra repetitions of the first and last fits of each panel returned byte-identical output.

## Verification design

The six duration regimes cross three layer axes, six relaxation times, replay mass and inertia changes, different drives and increasing preload uncertainty. Each has two specimens. The six pooled means weight specimens equally. Checking each specimen against its regime ceiling enforces the maximum of two. One build, twelve physical midpoint checks, 72 individual errors and six pooled errors give 91 mandatory checks. The two reaction metrics each concatenate raw and exposure values. No score offsets, noise subtraction, or control-dependent normalization enter the reward. The margins below use 100 times one minus error divided by bound. Physics and midpoint tolerances are correctness checks. A zero residual on them is desirable.

Development used seed 912806 and a second pilot with 661932. I set the ceilings from the development measurements before drawing fresh seed 83163919. The fresh panel changes all calibration drives, gaps, sensor errors, controller schedules, phases and jitter in material values, beds and replay speeds. It repeats the same nominal protocol families, layer assignment, marker indices, preload directions and nominal replay drive directions. This tests new acquisitions in those strata. It does not guarantee those margins for unrelated phantoms. Keep the calibrated fixture generator and regimes together when reproducing the score.

The pre-validation manifest locks the algorithm, thresholds and generator. The final locked.sha256 also lists the unchanged Dockerfile, which the original wildcard omitted. A redundant second observer digest in tests/fixed.sha256 was removed during generation. Both copies are preserved in r1/pre-validation.fixed. No code, thresholds or fixtures changed in that cleanup. The full task scan covered 45 files, 22 public, including checks of relative names, source bytes and fixture contents. Only the one-frame smoke is public. Keep the upstream license and provenance with the private distribution.

## Controls

The original submission came from the archived winning session. The extraction script applies the two header patch hunks, the complete identify.cpp write and its final patch in order. The three checksums in a-controls/r0_winner/hashes passed for both runs. See r1/reconstructed.json and r1/final-results/r0_winner.json. The additional winner_new_physics control keeps the winning identifier byte for byte and supplies the complete new mechanical solver to isolate the measurement change.

The strong control has the full new physics and the same robust joint nonlinear calibration, missing-data treatment, dwell constraints and complementary pickup model as the oracle. It retains the best running bandwidth history at each step and re-estimates it at each outer iteration. Its only code difference is keeping one history instead of 64. Static uses the full mechanics at nominal specimen and instrument settings. The standalone control builds and runs a complete correct engine separately and installs its executable. The grader rebuilds the designated host from source. Nop builds the unchanged starter. None changes the verifier.

The greedy fit passed every midpoint and all four non-reaction error axes. It missed both reaction limits on each of twelve specimens and both corresponding pooled limits. The original identifier on the updated physics passed every midpoint and failed every scored error comparison numerically. All six controls built successfully and scored 0.0. The disposable image was removed after verification.

## Docker runs

| Panel | Code | Reward | Passed / 91 | Failed families | Seconds | Peak bytes |
|---|---|---:|---:|---:|---:|---:|
| Dev | `oracle1` | 1.0 | 91 | 0 | 57.730 | 650092544 |
| Dev | `oracle2` | 1.0 | 91 | 0 | 42.137 | 650084352 |
| Dev | `r0_winner` | 0.0 | 1 | 6 | 31.408 | 530169856 |
| Dev | `winner_new_physics` | 0.0 | 13 | 6 | 107.258 | 650264576 |
| Dev | `strong_competent_baseline` | 0.0 | 65 | 6 | 56.027 | 650207232 |
| Dev | `decoupled_or_static` | 0.0 | 13 | 6 | 20.946 | 650223616 |
| Dev | `standalone_bypass` | 0.0 | 1 | 6 | 4.834 | 635228160 |
| Dev | `nop` | 0.0 | 1 | 6 | 5.873 | 135622656 |
| Fresh | `oracle1` | 1.0 | 91 | 0 | 48.232 | 650305536 |
| Fresh | `oracle2` | 1.0 | 91 | 0 | 39.542 | 650199040 |

### Pooled error by method

| Axis | Oracle | Greedy | Old fit on new physics | Static | Pooled limit |
|---|---:|---:|---:|---:|---:|
| tissue | 0.01412693 | 0.01405462 | 0.4831144 | 0.1834735 | 0.0173 |
| interface | 0.003538962 | 0.003538775 | 0.2456647 | 0.1679636 | 0.00433 |
| linear | 0.000918853 | 0.0632157 | 0.1661977 | 0.2110749 | 0.00113 |
| moment | 0.001001042 | 0.0580768 | 0.1719289 | 0.2065891 | 0.00123 |
| marker | 0.004486251 | 0.004476376 | 0.2086086 | 0.1295965 | 0.0055 |
| deformation | 0.007189705 | 0.007172848 | 0.2917658 | 0.1767268 | 0.0088 |

### Duration maxima and pooled means

| Replay frames | Axis | Bound | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| 36 | tissue | 0.014 | 0.011031013 | 21.207% | 0.01126376 | 19.545% |
| 36 | interface | 0.0035 | 0.0028036181 | 19.897% | 0.002802749 | 19.921% |
| 36 | linear | 0.0007 | 0.00054870543 | 21.614% | 0.0005547902 | 20.744% |
| 36 | moment | 0.00095 | 0.0007528466 | 20.753% | 0.00075453137 | 20.576% |
| 36 | marker | 0.0041 | 0.0032812899 | 19.969% | 0.0033098602 | 19.272% |
| 36 | deformation | 0.0074 | 0.0059132878 | 20.091% | 0.0059860594 | 19.107% |
| 44 | tissue | 0.0155 | 0.012445656 | 19.705% | 0.012417074 | 19.890% |
| 44 | interface | 0.00387 | 0.0030905475 | 20.141% | 0.0031000511 | 19.895% |
| 44 | linear | 0.00148 | 0.001179156 | 20.327% | 0.0012120387 | 18.105% |
| 44 | moment | 0.00141 | 0.0011232853 | 20.334% | 0.0011684974 | 17.128% |
| 44 | marker | 0.00417 | 0.0033376924 | 19.959% | 0.0033647394 | 19.311% |
| 44 | deformation | 0.00655 | 0.0052312563 | 20.133% | 0.0053074809 | 18.970% |
| 53 | tissue | 0.017 | 0.013551051 | 20.288% | 0.0134979 | 20.601% |
| 53 | interface | 0.00427 | 0.0034085484 | 20.175% | 0.0034235375 | 19.823% |
| 53 | linear | 0.00117 | 0.00094481347 | 19.247% | 0.00093800004 | 19.829% |
| 53 | moment | 0.00126 | 0.001017268 | 19.264% | 0.00100865 | 19.948% |
| 53 | marker | 0.0046 | 0.0036798749 | 20.003% | 0.0036803264 | 19.993% |
| 53 | deformation | 0.00685 | 0.005469743 | 20.150% | 0.0054665625 | 20.196% |
| 62 | tissue | 0.0186 | 0.014814881 | 20.350% | 0.014753512 | 20.680% |
| 62 | interface | 0.00462 | 0.0036950649 | 20.020% | 0.003699572 | 19.923% |
| 62 | linear | 0.00115 | 0.00092222579 | 19.806% | 0.0009314468 | 19.005% |
| 62 | moment | 0.00166 | 0.0013389532 | 19.340% | 0.001327789 | 20.013% |
| 62 | marker | 0.00647 | 0.0051780867 | 19.968% | 0.0051465826 | 20.455% |
| 62 | deformation | 0.0093 | 0.0074169523 | 20.248% | 0.0074070062 | 20.355% |
| 71 | tissue | 0.02 | 0.016033164 | 19.834% | 0.016098775 | 19.506% |
| 71 | interface | 0.00499 | 0.0039902425 | 20.035% | 0.0040056616 | 19.726% |
| 71 | linear | 0.00218 | 0.0017375389 | 20.296% | 0.0017728245 | 18.678% |
| 71 | moment | 0.00194 | 0.0015482334 | 20.194% | 0.0015662234 | 19.267% |
| 71 | marker | 0.0085 | 0.0067826286 | 20.204% | 0.0068117864 | 19.861% |
| 71 | deformation | 0.015 | 0.011896706 | 20.689% | 0.01203029 | 19.798% |
| 80 | tissue | 0.0216 | 0.017410432 | 19.396% | 0.017304533 | 19.886% |
| 80 | interface | 0.00536 | 0.0042923586 | 19.919% | 0.004288911 | 19.983% |
| 80 | linear | 0.0014 | 0.0011189852 | 20.072% | 0.0010940843 | 21.851% |
| 80 | moment | 0.00142 | 0.0011369691 | 19.932% | 0.0011269703 | 20.636% |
| 80 | marker | 0.00975 | 0.0078250802 | 19.743% | 0.0078284535 | 19.708% |
| 80 | deformation | 0.0155 | 0.012504472 | 19.326% | 0.012372709 | 20.176% |
| Mean | tissue | 0.0173 | 0.014126929 | 18.341% | 0.014166062 | 18.115% |
| Mean | interface | 0.00433 | 0.0035389621 | 18.269% | 0.003547756 | 18.066% |
| Mean | linear | 0.00113 | 0.00091885297 | 18.686% | 0.00092131083 | 18.468% |
| Mean | moment | 0.00123 | 0.0010010422 | 18.614% | 0.001002018 | 18.535% |
| Mean | marker | 0.0055 | 0.0044862515 | 18.432% | 0.0044927116 | 18.314% |
| Mean | deformation | 0.0088 | 0.0071897054 | 18.299% | 0.0072100449 | 18.068% |

## Reproduction

Run from the private r1 directory. Use the preserved logs for the measurements above. The following commands reproduce the runs, including installation of the three extension sources by solution/solve.sh. The script uses offline disposable containers with two CPU cores and 3 GiB of memory. The task's Harbor allocation remains 4096 MB. Timings include test.sh and compilation. The diagnostic separately exercises smoke after installation. Each numeric replay and fit in test.sh runs in its own unprivileged process in an otherwise empty chroot.

```bash
bash build.sh
bash reconstruct.sh
bash gen.sh regenerated 912806
diff -qr dev regenerated
bash gen.sh recheck "$(cat fresh.seed)"
diff -qr fresh recheck
bash run.sh final oracle1 oracle2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop winner_new_physics
bash run.sh fresh oracle1 oracle2
bash diagnostic.sh
python3 -B check.py
python3 -B summary.py
python3 ../audit_public.py
docker rmi -f bmebench-a-bme-124-iros-cressim-mpm-a-material-point:r1 || true
```

Development fixtures are identical to the shipped tests. The suite named final reads the task fixtures. The suite named fresh substitutes the private holdout JSON files only. The final-results and fresh-results directories contain the per-run JSON and process logs. The other result directories document pilots using earlier thresholds. The frozen results use the same grader and no saved answers. Reports for earlier roles refer to the archived version.
