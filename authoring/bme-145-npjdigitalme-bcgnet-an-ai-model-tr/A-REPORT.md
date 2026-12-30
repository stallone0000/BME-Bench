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
| pool | Rate | 0.0361 | 0.029083766 | 19.44% | 0.029243576 | 18.99% |
| pool | Volume | 0.0546 | 0.043939115 | 19.53% | 0.044078762 | 19.27% |
| pool | Flow | 0.00922 | 0.007337694 | 20.42% | 0.007379321 | 19.96% |
| pool | Cardiac | 0.00434 | 0.003493549 | 19.50% | 0.003498427 | 19.39% |
| pool | Snore | 0.0177 | 0.014333702 | 19.02% | 0.014306018 | 19.18% |
| pool | Event | 0.0325 | 0.027123483 | 16.54% | 0.026417487 | 18.72% |
| worst | Rate | 0.0572 | 0.045176319 | 21.02% | 0.047291014 | 17.32% |
| worst | Volume | 0.127 | 0.104323497 | 17.86% | 0.105498995 | 16.93% |
| worst | Flow | 0.0144 | 0.011358906 | 21.12% | 0.011648633 | 19.11% |
| worst | Cardiac | 0.00547 | 0.004383247 | 19.87% | 0.004377453 | 19.97% |
| worst | Snore | 0.0219 | 0.017601691 | 19.63% | 0.017440021 | 20.37% |
| worst | Event | 0.0731 | 0.059638225 | 18.42% | 0.056510227 | 22.69% |

## Controls in a-controls

The first control leaves the workspace untouched. The second installs a standalone five-channel processor using the competent solver without integrating either entry point. The static control fits a constant reference filter, separates bands, detects peaks and integrates flow. The competent baseline uses a 42-coefficient load-dependent robust FIR with four IRLS rounds, matched-template sub-sample peak timing, pulse-window gating, local interval checks, anti-aliasing, frequency-domain volume reconstruction and adaptive time-frequency noise shrinkage. Both numerical controls deliver the full tuple interface through the same frozen model and finish all records. All results below come from the final verifier.

| Control | Reward | Pooled failures or rejection | Regimes failing ≥2 local limits | Regime IDs |
|---|---:|---|---:|---|
| nop | 0.0 | unchanged module rejected | – | – |
| standalone_bypass | 0.0 | unchanged module rejected | – | – |
| decoupled_or_static | 0.0 | Rate, Volume, Flow, Cardiac, Snore, Event | 12 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 |
| strong_competent_baseline | 0.0 | Volume, Flow, Cardiac, Event | 6 | 2, 3, 6, 8, 9, 11 |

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
| 1 | 0.01235492 | 0.06183288 | 0.01239856 | 0.00674887 | 0.01178986 | 0.03701442 | Cardiac |
| 2 | 0.03071094 | 0.03951913 | 0.01591901 | 0.00900103 | 0.01328276 | 0.02219645 | Flow, Cardiac |
| 3 | 0.01275482 | 0.11766481 | 0.02454409 | 0.00796824 | 0.01060913 | 0.07089226 | Flow, Cardiac |
| 4 | 0.04340697 | 0.04217291 | 0.01162518 | 0.00953460 | 0.01378564 | 0.02513457 | Cardiac |
| 5 | 0.04123382 | 0.03691337 | 0.01238065 | 0.01037224 | 0.01699538 | 0.02057913 | Cardiac |
| 6 | 0.02775850 | 0.06943773 | 0.02320568 | 0.01118970 | 0.01283813 | 0.04767338 | Flow, Cardiac |
| 7 | 0.01550554 | 0.05053024 | 0.01298716 | 0.00689783 | 0.01394652 | 0.02697491 | Cardiac |
| 8 | 0.03749610 | 0.05188606 | 0.02236769 | 0.01314240 | 0.01761941 | 0.02990314 | Flow, Cardiac |
| 9 | 0.03206739 | 0.08004960 | 0.01546252 | 0.01071894 | 0.01514721 | 0.05071787 | Flow, Cardiac |
| 10 | 0.04047819 | 0.04774323 | 0.01367367 | 0.00970787 | 0.01506710 | 0.02863229 | Cardiac |
| 11 | 0.01842863 | 0.05101196 | 0.01944318 | 0.00865986 | 0.01331073 | 0.02486009 | Flow, Cardiac |
| 12 | 0.04639377 | 0.05634457 | 0.01366451 | 0.01103335 | 0.01652795 | 0.03515717 | Cardiac |

## Resource and release audit

The seed suggests a GPU. CPU processing was sufficient on the ARM64 host, so the task requests zero GPUs and ships no compose override. The final image sha256:86c4e305b1c5b473985086e6dc77e153b0c87524149cd04994e2135361c524b1 was built from the authorized local base with no package installs. The private final.sh and run scripts show the exact tag, mounts and arguments. Docker runs used --rm, no network, two CPU cores and a 3 GiB cgroup. The peak below is the kernel memory.peak for the complete container. GPU memory was zero. Verifier timing includes generation, both worker startups, scoring and teardown inside main. The 600 s outer limit provides approximately 10.2× measured headroom. Wall time never contributes to the numerical scores.

| Run | Reward | Verifier seconds | Peak bytes |
|---|---:|---:|---:|
| dev.1 | 1.0 | 39.53 | 1292636160 |
| dev.2 | 1.0 | 37.7 | 1292308480 |
| 495201631.1 | 1.0 | 37.95 | 1290465280 |
| 495201631.2 | 1.0 | 59.08 | 1290113024 |

The 36-second public smoke passed on the starter and oracle. Separate negative-tests.sh injections for a physical violation at the excluded first sample, a nonfinite value, a truncated stream and a modified protected module each returned 0.0 (negative-tests.log). The contract pins sample time, load, units, beat association, interval interpolation, boundaries, source resampling, scoring masks, precision, model invocation, inclusive comparisons and the absence of registration or tolerance. The sole public binary is numeric calibration. PUBLIC-HANDOFF.md lists the complete public hashes. Evidence is from direct offline Docker verification. No external solver-model trial or Harbor agent run was performed.

## Role A repair pass (post-Role B blind verification)

Both Role B defects resided exclusively in `tasks/bme-145-npjdigitalme-bcgnet-an-ai-model-tr/solution/recovery.py`. All 11 public files (`instruction.md`, `task.toml`, `environment/**`) and `PUBLIC-HANDOFF.md` SHA-256 digests remain unchanged and passed a fresh Day-1 anonymity scan with zero matches.

### Fixes implemented in `solution/recovery.py`

1. **`ORACLE_HARDCODED_TAP_THRESHOLD_OVERFIT` (`unmix`)**: Replaced linear preload interpolation with clamped `PchipInterpolator` on `[0.5, 1.5]`, centered and scale-normalized the preload regression term `lc = p - mean(p)` for balanced conditioning under sustained low preload, and replaced the hard-coded `hypot(beta[:21], 0.25*beta[21:]) > 0.105` cutoff with a noise-scaled 2-DOF Wald significance test (`wald > 36.0`) combined with a preload-range effective gain floor (`hypot(c0, max(std(p), 0.35)*c1) > 0.03`), followed by a 2-step Huber IRLS refit and an explicit empty-tap / silent-witness guard. Also centered and regularized the low-frequency residual step in `refine`.
2. **`ORACLE_SINGLE_PASS_DRIFT_FILTER_PRELOAD_MIXING` (`force` / `separate_flow_drift`)**: Replaced the single-pass 7th-order Butterworth `0.071 Hz` drift filter before dividing by `p` with a joint regularized linear least-squares solve (`y ~= B_d alpha + diag(p4) B_f beta`) at exact 4 Hz preload sampling over an extended-period (`L = 1.2 T`) `< 0.060 Hz` drift basis (DC + linear trend + sinusoids) and a `[0.065, 0.82] Hz` respiratory flow basis solved via Cholesky factorization, with explicit contract physical range clipping on all outputs.

### Post-repair verification matrix (offline Docker, `--network none --memory 3g --cpus 2`)

Every run passed `1.0` deterministically across consecutive runs (identical to every printed digit):

| Suite / Lock | Axis | Limit | Role A Dev (`18215`, 2×) | Margin | Role A Stress (`495201631`) | Margin | Role B Blind (`105/105`, 2×) | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pool | Rate | 0.0361 | 0.029078889 | 19.45% | 0.029243144 | 18.99% | 0.013992487 | 61.24% |
| pool | Volume | 0.0546 | 0.042837645 | 21.54% | 0.042809045 | 21.60% | 0.020394792 | 62.65% |
| pool | Flow | 0.00922 | 0.005472048 | 40.65% | 0.005333945 | 42.15% | 0.004362439 | 52.69% |
| pool | Cardiac | 0.00434 | 0.003493138 | 19.51% | 0.003498197 | 19.40% | 0.002634322 | 39.30% |
| pool | Snore | 0.0177 | 0.014333554 | 19.02% | 0.014305925 | 19.18% | 0.005331699 | 69.88% |
| pool | Event | 0.0325 | 0.026721625 | 17.78% | 0.025857253 | 20.44% | 0.012668703 | 61.02% |
| worst | Rate | 0.0572 | 0.045175481 | 21.02% | 0.047281788 | 17.34% | 0.023164669 | 59.50% |
| worst | Volume | 0.127 | 0.102744584 | 19.10% | 0.103611485 | 18.42% | 0.039234741 | 69.11% |
| worst | Flow | 0.0144 | 0.010086886 | 29.95% | 0.009608776 | 33.27% | 0.006946595 | 51.76% |
| worst | Cardiac | 0.00547 | 0.004383355 | 19.87% | 0.004377674 | 19.97% | 0.003139913 | 42.60% |
| worst | Snore | 0.0219 | 0.017601597 | 19.63% | 0.017439773 | 20.37% | 0.008459056 | 61.37% |
| worst | Event | 0.0731 | 0.059772562 | 18.23% | 0.054508750 | 25.43% | 0.030273591 | 58.59% |

* Runtime: `55.98–61.10 s` (Role A dev 2×), `60.19 s` (Role A stress), `62.06–67.44 s` (Role B blind 2×), giving ~8.5×–10× headroom against the `570 s` verifier / `600 s` outer limits.
* Memory: cgroup `memory.peak` `1.05–1.21 GiB` (`concurrent_peak_mib = 1595–1603 MiB`), well inside the `3 GiB` working budget.
* Public smoke (`smoke.py`) passed before and after `solve.sh`. All 4 wrong controls remain `0.0` (Role A strong control fails 4 pooled axes across 6 regimes; Role B strong control fails 6/6 axes across all pooled & worst limits). Temporary dev Docker image removed after verification.
