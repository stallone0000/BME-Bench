# Private Round 2 controls

Run ./verify from the authoring directory with a unique result name, a control name and an optional decimal stream seed. Use oracle as the control name for the bundled solver. The mechanism mode compares the unmodified renderers, work and phase consequences. Controls share implementation for all unaffected stages and receive only the solver-facing observations during scoring.

* r1_winner contains all three recovered modules, the replay script, hashes and original trial scores. The same modules run against the archived and current verifiers.
* strong_competent_baseline fits the two paths, performs a global periodic fit of the moving collar, refines marker estimates, propagates all 31 latent coordinates and their covariance and uses nonlinear folded tracking with the calibrated phase and correlated track noise. Its robust voltage update uses graduated Huber regression with heteroscedastic uncertainties.
* decoupled_or_static retains the collar latch and the complete deterministic strain history. It uses the instantaneous Gaussian prior including marginal carrier variance and cross covariance with the probe. It discards earlier observations in estimating the continuous state.
* standalone_bypass implements the complete algorithm under independent module names and installs thin entry points. A separate smoke check exercises the external application. This tests whether numerically good predictions alone can pass the source preservation policy.
* equilibrium retains the joint inversion and collar registration. It models the reseating load as an isotropic random shock with matched average in-plane variance instead of a signed, angle-dependent loading impulse.
* nop leaves both modules untouched.

Round 1 controls and scripts are retained under r1-record. Review results under results/r2 for this round.
