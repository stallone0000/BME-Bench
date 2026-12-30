# Role A engineering and discrimination report

## Fit and scope

The checked-out encoder, transfer and gated inference code is runnable offline at reduced width. See PROVENANCE.md for the version distinction between the supplied full text and journal citation, commit identity, and section-to-code map. No B or C reports existed. The study's clinical checkpoint is absent. The benchmark uses new phantom-only calibration and tests a sensor replacement at the signal extraction and transfer boundary. It makes no diagnostic or clinical accuracy claim. No generic training exercise is required.

Each suite synthesizes 18 hours of sensor data across 216 separate 300 s records. Independent streams represent volume and its flux, respiratory sinus arrhythmia, variable I-J-K forces, attenuation episodes with rebound, and inspiratory harmonics plus turbulence. A mechanical transmission path through the bed produces multiple positive and negative echoes whose coefficients depend on changing load. The unloaded reference is noisy. Bed motion includes transient movement, low-frequency sway in the respiratory range, resonant interference and wideband rattling. Preload, postural settling, sensor noise and drift affect the inversion. The reference instrument provides labels only to the verifier.

The twelve profiles in order emphasize slow pulse, faster breathing, slow breathing under sway, fast pulse with vibration, weak stroke with noise, high respiratory modulation and travel, low pulse with loud inspiratory vibration, rapid breathing with large excursions, slow respiration with high electronics noise, low stroke under large combined motion, strong sway with high modulation, and dominant bed vibration. Their random phases, event depths and timing, mechanical paths, widths, rate trajectories, loading, noise and transitions vary independently by case. The stress run keeps the profile definitions and redraws all these variables.

## Execution and coupling

1. The only candidate entry points extend the upstream extractor and transfer modules. The first process reconstructs physical force channels at 2/50/400 Hz. A separate process gets only the float32 flow and cardiac estimates. Its two 4 Hz outputs represent instantaneous rate and standardized volume. Direct errors constrain all five signals.
2. The grader strips candidate regions from the model it evaluates and verifies the frozen sources and raw weight digest. The original default_extractor slices all channels, the five residual branches encode one-second tokens, and transferred features are added to three gated branches before rotary temporal context, CLS removal and the upstream sequence projection. Clean and estimated streams undergo this same full-record inference. No submitted probability is accepted. In a separate ablation of the first record per development profile, setting one input at a time to its neutral value changed event probability by mean record RMSE 0.01270, 0.51361, 0.01328, 0.01531 and 0.01348 respectively in contract order (ablate.py and ablation.log). Every branch affects the score.
3. The oracle fits a sparse load-dependent impulse response, refits selected paths robustly and aligns J complexes. It estimates residual transmission from a motion band after beat cancellation, conditions the cardiac estimate on background flow and projects aligned pulses onto a learned low-dimensional shape space. It uses spectral noise suppression for vibration and removes drift before gain correction for flow. Transfer resolves fractional beat times, interval interpolation and a band-limited antiderivative. No hidden fixture parameters, event timing or labels enter this solver.
4. The six errors interact. Removing low frequencies can erase real cardiac content, residual pulse area distorts flux and integrated volume, and a small temporal error can disrupt the event posterior. All 72 regime comparisons and six pooled comparisons are mandatory. Every sample including the margins is subject to the physical range and finite checks.

## Calibration and independent verification

The first reference left enough cross-talk that the strong control breached two local caps together in only one group. The second pass added the residual path and pulse-shape refinements above. Sub-sample registration stabilized the shape projection. The first 12-record-per-profile holdout (79237123) passed twice but the event margins were 14.0% worst and 25.1% pooled. This was treated as calibration evidence. We enlarged each profile to 18 records and changed the event caps from 0.0334/0.0717 to 0.0325/0.0731. The other five pairs stayed fixed. The earlier runs are retained in firstcheck/. On the expanded first holdout the two event margins became 20.78% pooled and 16.68% worst (expanded.log). The final independent stress seed was set after the final calibration decision. No seed selection by outcome.

Development seed 18215 and fresh stress seed 495201631 use identical verification except the seed. Each ran twice in new containers. Group rows and aggregate values agreed at every printed digit. Margin is 100 × (limit − score) / limit, using the maximum over groups for the worst lock. All four runs passed the discrete gates, including both edits, integrity, tuple schema, clocks and lengths, finite outputs and bounds. These exact pass/fail checks have no continuous margin.

| Lock | Axis | Limit | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|
@@METRICS@@

## Controls in a-controls

The first control leaves the workspace untouched. The second installs a standalone five-channel processor using the competent solver without integrating either entry point. The static control fits a constant reference filter, separates bands, detects peaks and integrates flow. The competent baseline uses a 42-coefficient load-dependent robust FIR with four IRLS rounds, matched-template sub-sample peak timing, pulse-window gating, local interval checks, anti-aliasing, frequency-domain volume reconstruction and adaptive time-frequency noise shrinkage. Both numerical controls deliver the full tuple interface through the same frozen model and finish all records. All results below come from the final verifier.

| Control | Reward | Pooled failures or rejection | Regimes failing ≥2 local limits | Regime IDs |
|---|---:|---|---:|---|
@@CHECKS@@

Numerical control scores in contract order. The two other controls terminate at the integration check.

| Control | Lock | Rate | Volume | Flow | Cardiac | Snore | Event |
|---|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | pool | 6.652124363 | 0.337964022 | 0.196342759 | 0.070055405 | 0.059318158 | 0.206924806 |
| decoupled_or_static | worst | 17.489454269 | 0.539974029 | 0.326216277 | 0.109855044 | 0.084957271 | 0.310274455 |
| strong_competent_baseline | pool | 0.029882466 | 0.058758874 | 0.016472659 | 0.009581244 | 0.014243319 | 0.034977974 |
| strong_competent_baseline | worst | 0.046393767 | 0.117664809 | 0.024544087 | 0.013142396 | 0.017619409 | 0.070892258 |

Strong control by regime, with local failures evaluated against the worst-regime column only.

| Regime | Rate | Volume | Flow | Cardiac | Snore | Event | Failed axes |
|---:|---:|---:|---:|---:|---:|---:|---|
@@DETAILS@@

## Resource and release audit

The seed suggests a GPU. CPU processing was sufficient on the ARM64 host, so the task requests zero GPUs and ships no compose override. The final image @@IMG@@ was built from the authorized local base with no package installs. The private final.sh and run scripts show the exact tag, mounts and arguments. Docker runs used --rm, no network, two CPU cores and a 3 GiB cgroup. The peak below is the kernel memory.peak for the complete container. GPU memory was zero. Verifier timing includes generation, both worker startups, scoring and teardown inside main. The 600 s outer limit provides approximately @@HEAD@@× measured headroom. Wall time never contributes to the numerical scores.

| Run | Reward | Verifier seconds | Peak bytes |
|---|---:|---:|---:|
@@TIMES@@

The 36-second public smoke passed on the starter and oracle. Separate negative-tests.sh injections for a physical violation at the excluded first sample, a nonfinite value, a truncated stream and a modified protected module each returned 0.0 (negative-tests.log). The contract pins sample time, load, units, beat association, interval interpolation, boundaries, source resampling, scoring masks, precision, model invocation, inclusive comparisons and the absence of registration or tolerance. The sole public binary is numeric calibration. PUBLIC-HANDOFF.md lists the complete public hashes. Evidence is from direct offline Docker verification. No external solver-model trial or Harbor agent run was performed.
