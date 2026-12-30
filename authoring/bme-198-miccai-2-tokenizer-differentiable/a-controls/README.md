# Private Round 2 controls

Build the task environment under the tag in ../run.sh. From the authoring directory run ./paired2.sh archive-blas r1_winner and ./verify.sh strong_competent_baseline decoupled_or_static standalone_bypass nop. Each mode installs into its own disposable workspace. The verifier and image are identical across modes. Logs are under ../logs/r2.

* r1_winner is the recovered logged submission, including its helpers and exact readout.
* strong_competent_baseline combines core.py, strong_competent_baseline.py and response.py. It optimizes all five losses with the full dynamic recurrence, 16 constraints, four independent density-weighted hierarchical initializations, gradient-based support recruitment, progressive support pruning, augmented Lagrangian fits and Newton projection. It selects among feasible fits. It commits to the sparse supports after pruning.
* decoupled_or_static fits a five-start multiscale quadrature to the phase average with loss rebalancing. It implements the exact readout.
* standalone_bypass verifies its own dense attention responses and Jacobian independently of the two extension points. No grading input is read by that predictor.
* nop leaves the starter unchanged.

audit2.py checks the solution objective against directional differences. readout_audit.py checks pack and read gradients independently. Other experimental files predate this round.

The paired reproduction executes run_verifier.py under a 600 second timeout with a single BLAS worker inside the standard two CPU container. The archived replay mounts the original reader and verifier. Both use the same recovered extension modules. The hash checks in install.sh run before copying.
