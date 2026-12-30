# Round 2 Role A verification

## Scope

A single field-reconstruction task now couples the array to a thermal controller and to a moving, phase-wrapped optical bridge. The 48 frozen operator outputs still set every sector envelope. Calibration and the three-dimensional coherent sum share the same physical coordinates and frequencies. Only readings and commanded drives enter the worker. No direct temperature, trim, piston or deformation labels enter the stream.

A block heats the gel in proportion to local squared pressure, absorption and effective dwell. Three conservative substeps exchange energy across the heterogeneous grid before cooling. Eight local temperature averages set the next block’s nonlinear delay and transmission trim, including the first monitor slot. Fast pad motion and creep now progress at different rates during a partial scan. The lagging hydrophone observes the transition under slips, drift and impulses. Eight interferometric paths observe the endpoint through a changing sensitivity matrix with a shared unknown displacement and wrapped phases.

The four regimes pair difficulties previously separated across six groups. They cover tilted incidence, shadow plus late motion, persistent creep plus detector lag and slow cooling, and split delay clusters plus aperture dropout. Each regime has 76 independent sessions. Each suite commits 2,736 responses covering 32,832 three-dimensional fields. Scoring commits each response before requesting the next packet. Two complete sessions are repeated in reverse order in a new process. All 30 limits are inclusive. Commission and Tracking score unwrapped complex log response. Peak uses the worst volume within each block, replacing the former pointwise 12% check. Field and Half-max retain the full volume and support measures. Thermal scores deposited energy and the accumulated temperature map after every block. Each pooled ceiling is stricter than the mean of the corresponding four regime ceilings.

## Grounding and physical checks

The official checkout is at a51acc7c6f0e2626703f02bf4137d1ce3daa30f2. PROVENANCE.md maps the paper and source. All five operator modules, the institutional MIT notice, bank loader and 93,980 float32 parameters match the archive byte for byte. The independent reference executes the dual encoder, CT stem, conditioned latent transformer and decoder using only verified immutable modules and prefixes. The servo, phantom heat exchange, pressure synthesis and optical fixture are synthetic engineering extensions. This benchmark has no patient validation or clinical dose interpretation.

The off-image check in r2/bench_checks.py compared a scalar interior-face loop, the vectorized grader and the solution on one additional phantom per regime. Across 36 blocks the largest temperature difference was 1.78e-15 K. The energy balance was checked before and after cooling. Even using the true fields, retaining just the two latest drive blocks produced mean 400 kHz trim errors of 0.0449, 0.1000, 0.0735 and 0.1007 over the subsequent transitions in those examples. See r2/bench_checks.log.

## Archive reproduction and interventions

The first reconstruction from shell writes passed the archive but its metrics differed. The raw rollout revealed three additional edits. The final recovery script replays command items 9, 12, 14, 20 and 23 against the archived starter and applies all three edits from zero-based rollout lines 129, 162 and 231. Digests are in r2/recovery.log. The unchanged installer copies the resulting four files from a-controls/r1_winner/models. The final archive check compares every regime and pooled metric, peak diagnostic and check count against the original Harbor receipt.

The oracle fits commissioning phasors and circular bursts, then propagates the joint load and creep covariance. It compares shock hypotheses after acoustic refinement. It conditions the result on the correlated phase differences, integrating over plausible integer lifts and updating the full covariance. The temperature recurrence runs on the committed coherent field. No seed or regime label enters the solution.

The acoustic baseline retains the complete heat recurrence, two mechanical time courses, covariance, discrete shock comparison and detector registration. The local phase variant also uses the optical data, resolving each difference separately against a shared reference. The decoupled variant retains joint optical and acoustic inference but assumes fixed electronic trim. The standalone control uses a CT-integral attenuation model with the supplied free field. The nop leaves all starter methods untouched.

## Docker and reproducibility

All manual containers used the requested ARM64 tag, automatic removal, network disabled, 2 CPUs, 3072 MiB with no swap expansion and no GPU. The setup and grader ran outside the public image. Each candidate ran under uid and gid 65534 without supplementary groups. The public commissioning-only check passed on dummy inputs. An import-time library lookup in the base runtime intermittently spawned ldconfig. The runner resolves the installed libdl soname directly during the PyTorch import and restores the standard resolver immediately. The single-process check remains active from launch.

