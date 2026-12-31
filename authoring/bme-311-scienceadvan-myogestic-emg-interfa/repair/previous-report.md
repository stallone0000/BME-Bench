# Role A verification record

## Design and execution

The task implements headless proportional control of four fingers from a 32-channel forearm array. A private, seeded simulator generates raw signed 16-bit packets with 2 kHz colored interference, spatially overlapping motor territories, recruitment envelopes, sensor noise and electrical pickup. Each participant calibrates in isolation. The live stream adds coactivation, circumferential movements of the array, altered recruitment and contact artifacts. Synthetic reference positions exclude involuntary bursts. The simulator is a test of engineering behavior and makes no claims about patient efficacy.

The only live path is tests/worker.py → pipeline.Session → acquisition.bracelet → upstream decode_be_int16 → upstream stateful NotchFilter → paper Eq. (1) on the bracelet grid → causal 360-sample buffer → upstream RMS plus recipes.features.describe → outputs.filters.Controller → upstream GaussianFilter. The headless pipeline retains callback registration from upstream. Source digests protect the shipped path except for the two explicit extension regions. The verifier generates truth in a separate process, sends no live labels, waits for each output before sending more data, then independently checks the actuator response. These checks assume compliance with the code contract. The worker does not sandbox hostile Python. See PROVENANCE.md for the scientific mapping.

The reference implementation estimates electrode covariances at the live update rate. Per-person calibration isolates recruitment subspaces and sensor noise. Competing cylindrical placements are scored over time. Residuals between expected and observed power identify contacts to exclude when rebuilding the spatial inverse. An asymmetric estimator responds to release while suppressing fluctuations during holds. Final commands satisfy the rate and shared drive bounds. The competing locks measure hold and low-amplitude errors, moving in either direction, maintaining a target and avoiding chatter.

The static control uses regularized multi-output regression on two window lengths and enforces all drive constraints. The strong control fits a nonnegative power mixture from calibrated spatial templates. It runs iteratively reweighted least squares, projected coordinate refinement, circular placement tracking, temporal smoothing, amplitude compensation and a constrained output stage. The standalone control installs a working packet-based decoder outside the dispatch path. The untouched control keeps the starter. All four are under a-controls/.

## Calibration history

The first independent probe exposed sensitivity to contact loss. On seed 152326893 worst hold RMSE was 0.17827. Per-electrode quality tracking and updates to the estimator brought that down to 0.06232. A second probe on 214599123 passed but revealed excess slack in the open-hand regime guard. I added a coherence check to attenuate unexplained bursts and tightened the open-hand and closing ceilings. Seed 1077923649 passed twice but left 14.72% pooled hold-motion margin. I increased diffuse burst rejection and moved the pooled motion limit from 0.025 to 0.02555. These probes became development data.

I drew seed 1003361550 after freezing the final signal-processing and control code. It differs from development seed 312692 only in its random seed. Each suite contains 48 different wearer sessions across 12 regimes. The new suite passed on first exposure with 14.50% pooled motion margin. It contributed to final limit calibration. The decoder and fixtures remained fixed. Pooled motion is now capped at 0.026 and every regime must stay within 0.0299, with a tighter ceiling of 0.02785 for at least 11 regimes. The release ceiling tightened from 0.107 to 0.104. All measurements below use the final limits. There was no direct frontier agent trial in this authoring pass.

The private audit.py also exercises endianness and auxiliary exclusion, an impulse at the grid seam, left padding and eviction, inclusive quarter-flexion scoring, settled-hold offsets, safety rejection and independent servo reconstruction. Only a small shape check ships in the public workspace. No B or C reports were present.

## Measurements

Host Docker with CPU quota 2, all four thread settings at 2, no network or GPU, memory and swap combined capped at 3 GiB. Each run used a fresh automatically removed container. Seconds are shell elapsed seconds for the complete test script. Memory is the container cgroup peak, including signal generation and verifier. Neither is a score axis.

| Suite | Reward | s | Peak MiB | Timeout factor | SHA-256 of all drive and pose samples |
|---|---:|---:|---:|---:|---|
| dev-1 | 1.0 | 59 | 225.46 | 10.17× | ecbe85b77aac7afecfbfbb9baa066da808ec32095c471d9d77d85b628eed47b5 |
| dev-2 | 1.0 | 64 | 232.45 | 9.38× | ecbe85b77aac7afecfbfbb9baa066da808ec32095c471d9d77d85b628eed47b5 |
| fresh-1 | 1.0 | 61 | 223.08 | 9.84× | 7695ac60c5a3d553fa9b7264375f0c1b9c9b2def99680b4eb8a16074cd495c79 |
| fresh-2 | 1.0 | 55 | 221.62 | 10.91× | 7695ac60c5a3d553fa9b7264375f0c1b9c9b2def99680b4eb8a16074cd495c79 |

Headroom is 100 × (limit − measured) / limit. The regime row takes the largest RMSE separately for each axis. All entries use unrounded float64 comparisons in the verifier.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | hold | 0.0665 | 0.05410634 | 18.64% | 0.05376529 | 19.15% |
| pooled | open | 0.064 | 0.05129380 | 19.85% | 0.05134008 | 19.78% |
| pooled | closing | 0.115 | 0.09256534 | 19.51% | 0.09347532 | 18.72% |
| pooled | release | 0.091 | 0.07345165 | 19.28% | 0.07192876 | 20.96% |
| pooled | motion | 0.026 | 0.02020186 | 22.30% | 0.02184513 | 15.98% |
| worst | hold | 0.0796 | 0.06737677 | 15.36% | 0.06181978 | 22.34% |
| worst | open | 0.071 | 0.05991362 | 15.61% | 0.05555898 | 21.75% |
| worst | closing | 0.133 | 0.10863630 | 18.32% | 0.10990413 | 17.37% |
| worst | release | 0.104 | 0.08774962 | 15.63% | 0.07944185 | 23.61% |
| worst | motion | 0.0299 | 0.02248100 | 24.81% | 0.02539615 | 15.06% |
| Second largest | motion | 0.02785 | 0.02119500 | 23.90% | 0.02363623 | 15.13% |

For regime motion the binding headroom is the smaller of the two motion margins. This is the 11-of-12 condition on development and the hard maximum on the fresh suite. The separate nonbinding development maximum has 24.81% headroom.

All four oracle runs completed every interface, protected-source and actuator check. Zero violations were allowed and zero occurred for shape, finiteness, drive range, aggregate load, change limit and servo consistency. These are discrete gates with no percentage margin.

## Mechanical controls

| Control | Reward | Hold | Open | Closing | Release | Motion | Failing pooled axes | Regimes failing ≥2 | Time (s) | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| nop | 0.0 | 0.68045038 | 0.09121910 | 0.45783082 | 0.42107493 | 0.00000000 | hold, open, closing, release | 12 | 43 | 215.35 |
| standalone_bypass | 0.0 | 0.68045038 | 0.09121910 | 0.45783082 | 0.42107493 | 0.00000000 | hold, open, closing, release | 12 | 42 | 214.04 |
| decoupled_or_static | 0.0 | 0.29724564 | 0.11016502 | 0.22694558 | 0.19884191 | 0.03557386 | hold, open, closing, release, motion | 12 | 43 | 214.71 |
| strong_competent_baseline | 0.0 | 0.09947114 | 0.08332400 | 0.11696158 | 0.10358863 | 0.03832361 | hold, open, closing, release, motion | 11 | 69 | 214.31 |

All controls passed schema and actuator checks. The starter and external decoder produced identical registered trajectory digests. The following breakdown counts only per-regime ceilings.

| Index | Dominant challenge | Strong baseline failures |
|---|---|---|
| 0 | compound wear | open, motion |
| 1 | two-row shift | motion |
| 2 | fatigue | hold, open, motion |
| 3 | electronic noise | open, release, motion |
| 4 | motion transients | hold, open, release, motion |
| 5 | multi-contact loss | hold, open, motion |
| 6 | involuntary recruitment | hold, open, motion |
| 7 | broad territories | hold, open, release, motion |
| 8 | rapid transitions | open, release, motion |
| 9 | simultaneous drives | hold, open, closing, release, motion |
| 10 | shift with contact faults | hold, open, release, motion |
| 11 | mixed recruitment and drift | hold, open, motion |
