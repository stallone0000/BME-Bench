# Role A engineering report · Round 2

**bme-142-naturebiomed-towards-a-general-pur** · T07_NRE · neuro-signal · linux/arm64 · CPU

## Archived replay and structural changes

The original solver made a robust rolling Gaussian fit, used two subsequent frames and incorporated each retired readout into a prior. Its spatial operator included motion, susceptibility, timing and drift. I reconstructed the winning module and decoder edit from the recorded writes and patches of trial `bme-142-naturebiomed-towards-a-g__JbPRVRr`. The files are in `a-controls/r1_winner/`. The archived replay earned 1.0 on 40/40 checks. All 72 regime cells and six pooled values equal the original trial at full precision. See `r2/replay-match.json` and `r2/replay/`.

The interface and all old calibration fields survive. Each frame now commits on arrival. RF exposure follows moving tissue through a scanner profile. Variable excitation, unknown transmit gain and longitudinal recovery turn past motion into later contrast, even through complete data loss. Opposing through-plane shifts can produce similar instantaneous signals but different subsequent magnetization. Simultaneous slices exchange intensity before the log transform, with echo-specific calibration uncertainty. Each partner has its own anatomical warp and positive Jacobian. Paired intensity and longitudinal bounds are asserted during generation. The scored submission still returns exactly the two functional fields, with an explicit spatial-span tolerance.

The source and line-level crosswalk is in `PROVENANCE.md`. The fixed runner, window block, patch module, license and Dockerfile match the archived bytes. The generator uses the actual redundancy kernel on trailing windows, with a spatial selection threshold per echo and arrival. The decoder consumes restored windows and returns patch grids. The scorer uses float32 regional means and ten-region Pearson connectivity. Timing uses the scanner slice after warping both endpoints. The archived generator blended on reference slices first. That discrepancy was corrected here.

## Reference and checks

`solution/solve.sh` installs a decoder that projects an augmented state into the current measurement coordinates. It maintains a seven-lag conditional Gaussian approximation, shared regression coefficients, the previous functional endpoint, pose, transmitter and receiver calibration and the pre-pulse magnetization with cross-covariances. A whitened joint update differentiates both source images, the RF recursion, trilinear warp, Jacobian, and nonlinear intensity mixture. It uses competing through-plane starting poses, echo-level reliability, robust voxel weights and navigator rejection. It advances the spin state during packet loss. An emitted frame is never revised. This is a numerical approximation on synthetic scans, with no guarantee of optimality or clinical use.

The separate numerical checks in `r2/check2.log` compare the observation equation to a vectorized implementation on three echoes, compare its local derivatives to central differences, and perturb future values before mask generation. Maximum forward difference was below 5e-14, derivative error below 4.5e-8, and future changes altered 7,040 mask entries with zero prefix mismatches. A separate end-to-end bypass on a shifted clip produced bit-identical values to the oracle before the integrity rejection (`r2/bypass-equivalence.log`).

Each full run covers 576 clips, six regimes with two cohorts of 48 each. The 37 checks include nine integrity and repeatability checks, eight transport and zero-lookahead checks, five boundary cases, output validity, map span, memory, six regime decisions and six pooled decisions. Each regime decision enforces all six axes. The causal tests include frame zero, individual input groups, joint perturbation, shifted repacking and both divisible and partial temporal window truncations. All oracle order and causality differences were zero. The hard limits are 1e-12 for order, 1e-10 for causality, 1e-7 log percent for spatial residual and 3072 MiB for RSS.

## Freeze and independent validation

Calibration included seeds 20381700 and 55176223. An initial holdout at 2351876901 passed but showed excess worst-regime headroom of 24.89% on echo and 27.18% on peak. I treated that run as calibration, reduced the two limits from 0.226 and 0.411 to 0.2225 and 0.393, and ran a further holdout at 135881316. Its worst-regime connectivity margin was 27.65%. I retained those results for calibration and tightened the worst-regime connectivity limit from 0.0585 to 0.0556. The pooled connectivity and echo ceilings were centered at 0.052 and 0.206. No acquisition, estimator or scoring formulas changed. The final fresh seed 2797165444 is the first eight hex digits of the SHA-256 of the final `PUBLIC-HANDOFF.md`, interpreted as an unsigned integer. Only the verifier seed changes in the validation container. The final receipts are in `r2/locked/`. Earlier calibration receipts are excluded from the acceptance record. The oracle has no access to seeds, regimes or truth.

| Suite | Seed | Run | Checks | Verifier s | Docker wall s | 1200 s / wall | RSS MiB | Max span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 20381700 | 1 | 37/37 | 168.4 | 171.943 | 6.98× | 835.11 | 5.496e-14 |
| dev | 20381700 | 2 | 37/37 | 142.404 | 145.071 | 8.27× | 848.98 | 5.496e-14 |
| unseen | 2797165444 | 1 | 37/37 | 167.324 | 170.249 | 7.05× | 835.34 | 5.562e-14 |
| unseen | 2797165444 | 2 | 37/37 | 118.263 | 120.748 | 9.94× | 849.61 | 5.562e-14 |

Both repetitions on each seed earned 1.0. The SHA-256 of the sequence of binary output file digests matched for each pair, as did all unrounded scores. The slowest complete Docker run retained 6.98× headroom including startup, solution installation, generation, scoring and cleanup.

## Continuous limits

Headroom is 100 × (1 − score / ceiling). The binding regime score for an axis is the maximum of the six separate regime means for that axis. Easier individual regimes have more space under the same limit. No scores are rounded before grading.

| Scope | Axis | Ceiling | Dev | Margin | Fresh | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | BOLD | 0.198 | 0.158477 | 19.96% | 0.159805 | 19.29% |
| Pooled | Amplitude | 0.238 | 0.188317 | 20.88% | 0.187185 | 21.35% |
| Pooled | Temporal | 0.238 | 0.190298 | 20.04% | 0.190132 | 20.11% |
| Pooled | Connectivity | 0.052 | 0.041734 | 19.74% | 0.043390 | 16.56% |
| Pooled | Echo | 0.206 | 0.163616 | 20.57% | 0.163096 | 20.83% |
| Pooled | Peak | 0.357 | 0.283797 | 20.51% | 0.285239 | 20.10% |
| Worst regime | BOLD | 0.24 | 0.194162 | 19.10% | 0.201566 | 16.01% |
| Worst regime | Amplitude | 0.278 | 0.212443 | 23.58% | 0.219870 | 20.91% |
| Worst regime | Temporal | 0.249 | 0.202146 | 18.82% | 0.198898 | 20.12% |
| Worst regime | Connectivity | 0.0556 | 0.045645 | 17.90% | 0.045771 | 17.68% |
| Worst regime | Echo | 0.2225 | 0.175604 | 21.08% | 0.171761 | 22.80% |
| Worst regime | Peak | 0.393 | 0.328518 | 16.41% | 0.322461 | 17.95% |

### Dev scores by regime

The last two columns count the failed accuracy axes in each regime for the archived winner and the new strong baseline.

| Regime | BOLD | Amplitude | Temporal | Connectivity | Echo | Peak | Winner fails | Strong fails |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R01_excitation_switch | 0.142622 | 0.178054 | 0.184565 | 0.044117 | 0.156701 | 0.266551 | 6 | 6 |
| R02_leakage | 0.165494 | 0.204018 | 0.202146 | 0.041672 | 0.175604 | 0.300449 | 6 | 6 |
| R03_jerk_and_hold | 0.145508 | 0.178005 | 0.185423 | 0.037691 | 0.159076 | 0.270105 | 6 | 6 |
| R04_receive_reset | 0.152251 | 0.173241 | 0.188345 | 0.041554 | 0.156628 | 0.267378 | 6 | 6 |
| R05_packet_loss | 0.194162 | 0.212443 | 0.188529 | 0.045645 | 0.173512 | 0.328518 | 6 | 6 |
| R06_combined | 0.150824 | 0.184143 | 0.192783 | 0.039721 | 0.160177 | 0.269781 | 6 | 6 |

### Fresh scores by regime

| Regime | BOLD | Amplitude | Temporal | Connectivity | Echo | Peak |
| --- | --- | --- | --- | --- | --- | --- |
| R01_excitation_switch | 0.140582 | 0.177071 | 0.184911 | 0.040025 | 0.154285 | 0.255396 |
| R02_leakage | 0.155608 | 0.184767 | 0.193298 | 0.045771 | 0.165571 | 0.275482 |
| R03_jerk_and_hold | 0.155623 | 0.180416 | 0.190640 | 0.045441 | 0.164998 | 0.305199 |
| R04_receive_reset | 0.147918 | 0.172576 | 0.186520 | 0.042842 | 0.158567 | 0.269001 |
| R05_packet_loss | 0.201566 | 0.219870 | 0.186525 | 0.044748 | 0.171761 | 0.322461 |
| R06_combined | 0.157531 | 0.188410 | 0.198898 | 0.041512 | 0.163393 | 0.283896 |

## Private controls

| Control | Reward | Checks passed | Regimes failed | BOLD | Amplitude | Temporal | Connectivity | Echo | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1_winner | 0.0 | 19/37 | 6/6 | 1.517084 | 2.420815 | 1.075291 | 0.392273 | 2.890120 | 2.739385 |
| strong_competent_baseline | 0.0 | 25/37 | 6/6 | 0.353785 | 0.527133 | 0.318225 | 0.109289 | 0.549759 | 0.799436 |
| decoupled_or_static | 0.0 | 25/37 | 6/6 | 1.675592 | 3.674667 | 1.179060 | 0.427117 | 3.329505 | 2.844109 |
| standalone_bypass | 0.0 | 4/5 | integrity stop | — | — | — | — | — | — |
| nop | 0.0 | 4/5 | integrity stop | — | — | — | — | — | — |
| voxel_cauchy | 0.0 | 25/37 | 6/6 | 0.255962 | 0.266488 | 0.327250 | 0.072362 | 0.253738 | 0.655223 |

* `r1_winner` executed its archived two-frame smoother through the unchanged upstream interface. It failed 6 causal checks and all six regime decisions. See `r2/locked/ctrl_r1_winner/results.json` for each perturbation and raw metric.
* `strong_competent_baseline` uses the first full coupled reference implementation preserved in `a-controls/r2/joint.py`. It differentiates the entire acquisition including spin history, estimates shared calibration, screens readout groups, rejects voxel spikes and held navigation, and fits the current frame jointly after choosing the better prior or navigator pose. A single local fit can lock onto the wrong RF branch. All non-accuracy checks passed.
* `voxel_cauchy` keeps the multi-start search, calibration and full dynamics, with conventional voxelwise Cauchy weights in place of joint echo-group rejection. This isolates spatially coherent readout faults.
* `decoupled_or_static` performs causal normalized smoothing of the available voxels, echo regression and map projection.
* `standalone_bypass` decodes its own packet layout and calls the numerical reference while overriding the fixed forward path. The override check rejected it. `nop` leaves the starter unchanged and fails its integrity check.

## Reproduction and hygiene

The frozen task file list is `r2/frozen.sha256`. The public handoff covers only the nine public files. The starter smoke checks one small interface example. The anonymous build context contains no private workloads, seeds, numerical reference or provenance. The original license remains intact.

Run `r2/run_locked oracle dev 20381700`, `r2/run_locked oracle unseen 2797165444` and `r2/run_locked controls r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop r2/voxel_cauchy` after building the environment as `bmebench-a-bme-142-naturebiomed-towards-a-general-pur:r2`. The wrapper uses disposable offline ARM64 containers with two CPUs and 4 GiB. `r2/control_checks.json` records exact failures. The temporary tag was removed and checked absent. This is the Role A Docker record. Independent Role B verification remains pending.
