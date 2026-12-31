# Round 2 Role A verification

## System and scope

The task remains a single conditional protein trajectory decoder on the upstream matcher. The solver implements one method, with no alternative submission interface. The immutable sampler generates the bridge from the corrupted encoder. Both estimated fields flow through the fixed drift step. An independent formula checks both the standardized residual and the update. The pinned Kabsch code defines the physical alignment. See PROVENANCE.md and the accompanying upstream notice for the source mapping. These are synthetic four-helix inverse problems. The scores have no experimental or clinical validation.

Each assembly switches twice in one helix and twice in a pair with opposite signed screw motions. The inactive ensemble covers three collective modes and excludes these states. A shared registration error may now have both the displacement and spin of a real event. Direct readout subtraction mixes these errors with differential calibration. Common symmetric strain and an additional affine map with rotation and translation have independent change points. Gap placement preserves observations across switch boundaries. The six regimes stress mixed measurements, frequent common recalibration, screw-like misregistration, low interpolation times with outliers, long occlusion with stronger collective motion, and changing kinetics with frequent differential recalibration.

The reference solution jointly refines the detector transforms, per-record pose, collective motion and excited states. It combines robust relative affine fits and segmented strain estimates with a curved resting chart, temporally regularized least squares and a 21-state transition model. Within-transition contrasts help distinguish real switch boundaries from a persistent erroneous rigid transform. Dwell evidence is bounded and each participating helix has a separate amplitude estimate. The final reconstruction uses proper rigid copies with steric repair. No hidden constants, regime IDs or generator data enter the fit.

Each suite contains 192 independent assemblies, 27,648 transitions and a repeat after 191 intervening calls. The 384-case development pilot exceeded the 150-second runtime target on this shared host. The frozen suite retains six regimes with 32 assemblies each. Early pilots in evidence/r2 are excluded from the acceptance results. The initial holdout passed but gave only 13.83% pooled and 13.78% worst-regime gap margin. It is preserved in first-freeze as development evidence. Only the two gap limits changed from 0.291 and 0.303 to 0.298 and 0.310 Å. The second holdout also passed, but gave a 28.41% nonbinding fast-motion margin in R1. The final R1 fast ceiling was reduced from 0.330 to 0.326 Å before drawing another independent validation seed. See second-freeze for the complete previous oracle runs. The oracle, simulator, metrics and all control code stayed fixed. As a separate retrospective check, the report script applies the final limits to both earlier calibration sets as well. Every individual margin on those sets falls within 15–28%. The fast subset is the upper 64 of 568 lagged chain motions. Excessive smoothing misses rapid switches while spurious switching raises quiet-motion error. Absolute frame accuracy tests calibration and pose. Contact distances use the union of true and predicted contacts so expanding the assembly cannot remove the penalty for breaking true contacts. Transverse errors on missing chains test transfer from observed chains. Every prediction must satisfy chirality, rigidity, bond length, steric and field constraints.

## Mechanical replay and controls

The archived winning edits were reconstructed in order from the original agent trajectory. The replay on the archived verifier reproduced the original 1.0, including identical case records, regime scores, pooled scores and repeat. See a-controls/r1_winner, round1/edit*.sh and evidence/r2/verify_replay.py. Both versions accept the same method and argument shapes. No adaptation of the winner was needed.

The strong baseline fits both detector histories, the nonlinear ensemble chart, a temporal trajectory, consensus poses, shared offsets and a 21-state paired/single screw model. It infers dwell probabilities from profiled state fits to both observations. The static control registers each reference to observed bridge sites. The standalone control executes a reconstruction CLI on the example and leaves the required method unimplemented. The nop leaves the workspace unchanged. The last two fail at the interface, so they have no numerical means.

| Run | Reward | Valid assemblies | Failed regimes | Frame | Fast | Quiet | Contacts | Gaps | Wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 192 | 6 | 2.741094 | 1.399159 | 1.206042 | 0.890335 | 1.339332 | 68.573 | 979.88 |
| strong_competent_baseline | 0.0 | 192 | 4 | 0.378435 | 0.356748 | 0.184147 | 0.244001 | 0.255232 | 69.472 | 978.52 |
| decoupled_or_static | 0.0 | 192 | 6 | 2.940482 | 1.444410 | 0.168046 | 2.028880 | 1.550802 | 13.263 | 954.41 |
| standalone_bypass | 0.0 | 0 | — | — | — | — | — | — | 2.027 | 948.79 |
| nop | 0.0 | 0 | — | — | — | — | — | — | 1.545 | 948.72 |
| dev-1 | 1.0 | 192 | 0 | 0.328855 | 0.265332 | 0.150622 | 0.198621 | 0.234581 | 56.486 | 979.46 |
| dev-2 | 1.0 | 192 | 0 | 0.328855 | 0.265332 | 0.150622 | 0.198621 | 0.234581 | 61.892 | 979.38 |
| fresh-1 | 1.0 | 192 | 0 | 0.327885 | 0.266653 | 0.151257 | 0.198147 | 0.239491 | 66.278 | 980.02 |
| fresh-2 | 1.0 | 192 | 0 | 0.327885 | 0.266653 | 0.151257 | 0.198147 | 0.239491 | 56.917 | 980.01 |

## Oracle margins

Errors are in Å. Each parenthesis shows 100 × (1 − mean / applicable ceiling). The binding regime margin on each axis is the smallest across the six rows. The public contract lists all ceiling values and the regime order for the speed-dependent limits.

| Suite | Group | Frame | Fast | Quiet | Contact distance | Chain gaps |
|---|---|---:|---:|---:|---:|---:|
| dev-1 | pooled | 0.328855 (18.80%) | 0.265332 (17.85%) | 0.150622 (18.58%) | 0.198621 (18.60%) | 0.234581 (21.28%) |
| dev-1 | R0_coupled_nominal | 0.314595 (25.45%) | 0.241856 (24.89%) | 0.149075 (21.95%) | 0.187356 (25.95%) | 0.230184 (25.75%) |
| dev-1 | R1_multiaxial_recalibration | 0.317651 (24.73%) | 0.265137 (18.67%) | 0.149782 (21.58%) | 0.197093 (22.10%) | 0.232396 (25.03%) |
| dev-1 | R2_counterfeit_screw | 0.342436 (18.85%) | 0.255327 (23.33%) | 0.150332 (21.29%) | 0.205425 (18.80%) | 0.234444 (24.37%) |
| dev-1 | R3_low_t_heavy_outliers | 0.340900 (19.22%) | 0.285799 (18.34%) | 0.152906 (19.94%) | 0.206506 (18.38%) | 0.239911 (22.61%) |
| dev-1 | R4_long_chain_gaps_collective | 0.333701 (20.92%) | 0.249681 (21.48%) | 0.156982 (17.81%) | 0.200423 (20.78%) | 0.238623 (23.02%) |
| dev-1 | R5_nonstationary_kinetics | 0.323848 (23.26%) | 0.294194 (20.27%) | 0.144653 (24.27%) | 0.194924 (22.95%) | 0.231930 (25.18%) |
| fresh-1 | pooled | 0.327885 (19.04%) | 0.266653 (17.44%) | 0.151257 (18.24%) | 0.198147 (18.79%) | 0.239491 (19.63%) |
| fresh-1 | R0_coupled_nominal | 0.315438 (25.25%) | 0.254514 (20.96%) | 0.148198 (22.41%) | 0.190693 (24.63%) | 0.227117 (26.74%) |
| fresh-1 | R1_multiaxial_recalibration | 0.318878 (24.44%) | 0.264072 (19.00%) | 0.152009 (20.41%) | 0.192397 (23.95%) | 0.237453 (23.40%) |
| fresh-1 | R2_counterfeit_screw | 0.331256 (21.50%) | 0.242266 (27.25%) | 0.149897 (21.52%) | 0.197662 (21.87%) | 0.227189 (26.71%) |
| fresh-1 | R3_low_t_heavy_outliers | 0.335414 (20.52%) | 0.283873 (18.89%) | 0.153674 (19.54%) | 0.203383 (19.61%) | 0.256205 (17.35%) |
| fresh-1 | R4_long_chain_gaps_collective | 0.341414 (19.10%) | 0.253226 (20.37%) | 0.158223 (17.16%) | 0.204724 (19.08%) | 0.249431 (19.54%) |
| fresh-1 | R5_nonstationary_kinetics | 0.324911 (23.01%) | 0.301967 (18.17%) | 0.145538 (23.80%) | 0.200022 (20.94%) | 0.239548 (22.73%) |

Binding margins range from 17.16% to 22.61%. All individual regime margins range from 17.16% to 27.25%. The slowest full verifier took 66.278 seconds against 600 seconds, giving 9.05× headroom. Each seed reproduced all case records, including the repeated fields check, in two separate containers. The fresh suite differs from development only in the master seed.

## Reproduction

Run ./validate from this directory to check the hashes, rebuild offline, run physics checks, replay the archived winner, execute all five controls and both oracle repeats per seed, regenerate this report and remove the temporary image. The run and physics scripts set the four thread caps to two and limit containers to two CPUs and 4 GiB. The verifier independently caps process RSS at 3072 MiB. The evidence/r2 directory contains SHA-256 manifests, build log, seed, physics checks and per-run raw logs and JSON. The physics checks compare explicit independent reductions for every metric and reject reflected chains. The public snapshot and upstream source match are checked by audit.py. No hidden generation code or test datasets appear in the workspace. Role B and C reports in the parent authoring directory are historical Round 1 reviews.
