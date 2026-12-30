# Role A engineering report

## Scope and fit

The offline endpoint is cross-subject recovery of visual fields and hierarchical conditioning. The test uses the image branch up to the conditioning interface. It uses no hospital data, retrieval service, trained foundation weights or generative inference. The probe has fixed synthetic projections. Its error measures propagation of neural estimation errors through the actual routing code. It cannot establish semantic image fidelity, clinical safety or the accuracy of the large trained system. The public workspace contains one miniature interface check. No B or C report existed at intake.

Each of 24 simulated subjects per suite has 384 visual voxels, a 72-event localizer and three independently ordered presentations of 48 test stimuli. Each event has two signed contrast fields with 64 display sites each. Three vascular groups have different sampled hemodynamic kernels. Temporal nuisance, volume censoring, colored spatial physiology, motion-corrupted slabs and tracker origin changes are superposed on evoked activation. The 12 profiles in tests/phantom.py vary presentation rate, response width, tissue noise, temporal correlation, rejection rate, receptive field size, physiological load and cortical magnification. Each combines multiple perturbations.

## Execution path

The worker invokes BrainMoEMulti.forward in the modified upstream module. The three required bodies install calibration, physical response maps inside ExpertRouter, and shared-field recovery. The remaining source is checked by syntax tree. The parent retains ground truth and uses a separate frozen copy to regenerate maps and conditions from the returned W and X. Only fixed-size array bytes are accepted on the result pipe. The shared Harbor container assumes a cooperative solver with root access.

The image retains the Gaussian field kernel, linear projection, residual feature mixers, four binary expert levels and the soft timestep and latent-query branches. See PROVENANCE.md for source lines and modifications. On a separate subject (profile index 4, seed 4807459), forward hooks counted 15 ExpertRouter, 4 DiffuseTimeRouterAttn, 16 DiffuseSpaceRouterCrossAttn and 4 DiffuseRouter calls. Permuting fields changed conditioning by 75.71% in relative norm, zeroing queries by 84.55% and flattening time preferences by 72.39%. Independent Cartesian receptive fields agreed within 1.59e-15, a literal BOLD event sum within 3.78e-15, and the relative bilinear symmetry error of the augmented normal operator was 2.81e-15. See a-controls/mechanisms.py and results/mechanisms.log.

## Reference and calibration

The solution fits tuning after temporal whitening and nuisance removal across censor gaps. It accounts for shared physiological modes through a low rank precision correction. A block residual detector identifies unreliable readouts. An initial event inversion and spatial covariance filters estimate fixation bias by matching repeats to the tracked run. A matrix-free conjugate gradient solve estimates one field per identity jointly across repetitions and groups. It includes separate corrupted sample coordinates in the original scanner frame, with temporal cross terms and block preconditioning. The prior competes with edge retention. Tight clean-signal fit penalizes retained motion and excessive smoothing. The nonlinear probe responds to how estimation errors redistribute expert activity.

Development seeds were 172919 and 34051. In an intermediate calibration check (87421013 and 7067329) the peak condition error 0.14747341 left 13.25% under 0.170. The final cap is 0.175. The independent final stress seeds were 35073169 and 90415247, newly generated realizations of every profile with new subjects, stimuli, acquisition order, drift and noise. The final thresholds were fixed before these trials and identical in both suites.

## Numerical gates

Headroom is the remaining fraction of an upper error budget, 100 × (limit − measured error) / limit. Each worst value is the largest of 12 two-subject means. All limits apply before rounding.

| Lock | Error | Limit | Dev | Spare | Fresh | Spare |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Tuning | 0.0265 | 0.02161393 | 18.44% | 0.02111647 | 20.32% |
| Pooled | Field | 0.232 | 0.19003316 | 18.09% | 0.18601149 | 19.82% |
| Pooled | Edges | 0.369 | 0.30251147 | 18.02% | 0.29686881 | 19.55% |
| Pooled | BOLD | 0.0653 | 0.05336055 | 18.28% | 0.05162377 | 20.94% |
| Pooled | Condition | 0.15 | 0.12284299 | 18.10% | 0.12236816 | 18.42% |
| Worst | Tuning | 0.0355 | 0.02861262 | 19.40% | 0.02753155 | 22.45% |
| Worst | Field | 0.268 | 0.21898862 | 18.29% | 0.22263187 | 16.93% |
| Worst | Edges | 0.441 | 0.36095191 | 18.15% | 0.36418053 | 17.42% |
| Worst | BOLD | 0.0759 | 0.06154347 | 18.92% | 0.06194829 | 18.38% |
| Worst | Condition | 0.175 | 0.13835276 | 20.94% | 0.14476298 | 17.28% |

Exact gates carry no percentage slack. In each passing run all 144 offset entries matched (96 unanchored), all 24 subjects met dtype, shape, finiteness, tuning and field bounds, and every map and probe was consistent within the specified absolute tolerances. The verifier rejects altered frozen syntax.

## Verification

Harbor 0.28.0 loaded the task with verification enabled. Validation used the actual Docker test entry point for development and the same grader with independent input seeds for stress. CPU-only ARM64 execution used the requested base image, two CPUs, the two-thread environment, no network and a 3 GiB memory and swap ceiling. The private verify script records the exact invocation. Runtime includes interpreter startup and grading. Memory is the cgroup peak for the entire run. See results/*.log.

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 40.518 | 14.8× | 711.8 |
| dev2 | 1.0 | 36.063 | 16.6× | 704.7 |
| fresh1 | 1.0 | 36.526 | 16.4× | 708.9 |
| fresh2 | 1.0 | 36.776 | 16.3× | 709.2 |
| devfinal | 1.0 | 35.737 | 16.8× | 707.3 |
| nop | 0.0 | 4.255 | 141.0× | 602.6 |
| standalone_bypass | 0.0 | 2.992 | 200.5× | 603.1 |
| decoupled_or_static | 0.0 | 28.113 | 21.3× | 702.4 |
| strong_competent_baseline | 0.0 | 33.874 | 17.7× | 705.7 |

After restoring the third-party mixer license in trailing comments, the final rebuild (devfinal) reproduced the development digest. The two consecutive runs per suite matched byte for byte across all five output arrays for all subjects, with identical scores. The concatenated output SHA-256 digests were `d7f21ea990402ead30cc1a86e91e640a06c4e1eb1b618e7fb525135dbda15dc7` for development and `49d24d16b0fe1656519220be5af905f8d7b624d1b4196753a27f090bfb42a586` for stress.

## Four controls

The untouched starter and the external program leave the required methods unimplemented. The latter runs a working reconstruction on the smoke input through a separate entry point. Neither reaches numerical scoring. The decoupled control shares the reference calibration and registration, then fits temporally regularized per-run betas, estimates their resolution and leakage variances and combines repetitions by an independent covariance-weighted spatial inversion per identity.

The strong control shares robust calibration, spatial precision, slab detection, gaze alignment, the full joint multirun field model, prior and preconditioned iterative solve. It fills damaged samples by time interpolation before inversion. Rapid overlapping responses and correlated physiology propagate those fills to other estimates. It passed the exact checks and failed 4 pooled limits. It failed at least two regime ceilings together in 7 profiles and at least one in 9. No live frontier-agent trial was run.

| Pooled control | Tuning | Field | Edges | BOLD | Condition | Failed |
|---|---:|---:|---:|---:|---:|---|
| decoupled_or_static | 0.02161393 | 0.60232101 | 0.78876735 | 0.40419986 | 0.37582165 | Field, Edges, BOLD, Condition |
| strong_competent_baseline | 0.02161393 | 0.27794398 | 0.42721785 | 0.08262558 | 0.15882649 | Field, Edges, BOLD, Condition |

| Strong control by regime | Tuning | Field | Edges | BOLD | Condition | Failed ceilings |
|---|---:|---:|---:|---:|---:|---|
| rapid | 0.01802733 | 0.26706568 | 0.41258806 | 0.07922175 | 0.15778494 | BOLD |
| washout | 0.01957895 | 0.23738547 | 0.36649587 | 0.06991325 | 0.13736302 | None |
| motion | 0.02096207 | 0.29665477 | 0.45790104 | 0.10776805 | 0.17247593 | Field, Edges, BOLD |
| broad | 0.01894452 | 0.28538395 | 0.45636719 | 0.06119478 | 0.16472508 | Field, Edges |
| central | 0.01856173 | 0.27046712 | 0.40325973 | 0.07019182 | 0.14970306 | Field |
| respiratory | 0.02472656 | 0.28370180 | 0.44061986 | 0.08819475 | 0.16105298 | Field, BOLD |
| low_snr | 0.02861262 | 0.20572896 | 0.32202763 | 0.07182405 | 0.12141864 | None |
| peripheral | 0.02196103 | 0.27979076 | 0.44122634 | 0.07321264 | 0.15654605 | Field, Edges |
| scrubbing | 0.02002007 | 0.33502362 | 0.49409811 | 0.09969561 | 0.19239824 | Field, Edges, BOLD, Condition |
| slow | 0.02183178 | 0.23027231 | 0.35603599 | 0.07161911 | 0.13367174 | None |
| blink | 0.02260940 | 0.32850198 | 0.49794298 | 0.10254763 | 0.18578921 | Field, Edges, BOLD, Condition |
| mixed | 0.02353111 | 0.31535134 | 0.47805137 | 0.09612355 | 0.17298896 | Field, Edges, BOLD |

## Reproduction

From the benchmark root run `bash authoring/<task-id>/rebuild`, then `bash authoring/<task-id>/verify fresh1 fresh2 dev1 dev2 devfinal nop standalone_bypass decoupled_or_static strong_competent_baseline`. Remove the development image when done. Only the files in PUBLIC-HANDOFF.md are public. The manifest and private report can be regenerated with audit.py and make_report.py after the logs are complete.
