# Private source record

Theo Coleman. “BW-GLYCO: Physiology-First Causal State-Space Estimation, Interstitial Deconvolution, and Conformal Control Barrier Safety for Type 1 Diabetes.” Preprint dated December 18, 2026. Seed venue and year are ICLR 2026. The supplied 21-page manuscript does not establish conference publication. DOI absent. The repository README citation at lines 197–206 explicitly identifies this work as a 2026 preprint. The prefetched and repository PDFs have identical SHA-256 dd61e6b7efdfc47c9c945266cdd44a012eee3f4479d9047dc25bc1d76e8efe47.

- Paper https://raw.githubusercontent.com/c1theo/BW-GLYCO/main/paper/BW-GLYCO-T1D-Preprint.pdf
- Repository https://github.com/c1theo/bw-glyco at 75735f87ae91fcf9768663ac1c97f29ae6856a6e (local HEAD verified). See paper.pdf, paper.txt and upstream-repo symlinks. No upstream edits.
- No repair reports present at intake. The engineering target is Part II. Source review covered both parts and all paper sections including limitations.

## Crosswalk

| Paper | Source relative to upstream-repo | Scope |
|---|---|---|
| §2 (1)–(5), §5.2 (11) | t1d-unified/src/cid_meal_observer.py:50–161 physio_step_rk2, 165–215 sigma and open-loop propagation, 383–391 inject_announced_meal | Retain midpoint dynamics for both patient and model. Code uses I1,I2,X,Gp,Gint,D1,D2 order, basal-relative insulin, saturating glucose factor, renal loss and rate-scaled gut states. Use implementation where the text is schematic. |
| §2 (6), §6 Tables 7–10 | t1d-unified/src/metrics.py:9–16 magni_risk_array and compute_episode_metrics | Use exact logarithmic risk constants. The [85,315] mg/dL simulation envelope is benchmark-specific. Formula minimum is near 138, despite 112.5 in §2. |
| §3.1 (7), §3.2 (8), §3.3, §3.4 (9), §4 Tables 1–6 | t1d-forecast/src/physio_features.py (_causal_ew_poly_kernels, mechanistic_ode_forecast, extract_causal_physio_features, apply_online_causal_rls), physio_kalman_ssm.py (DiffCausalInterstitialDeconv, PhysioKalmanSSMNet), t1d-forecast/verify_t1d_forecast.py | Causal horizon discipline, no neural training or external cohorts in this task. |
| §5.1 (10) | t1d-unified/src/cid_meal_observer.py:218–251 UnifiedPhysioParams.from_clinical | Retain prior including pool cap in code. Replace default lags with episode calibrations. |
| §5.2 (11), §5.3 (12), §5.4 Prop. 1 | t1d-control/src/ukf_observer.py AdaptivePhysioUKF, t1d-control/src/mpc_core.py:25–326 evaluate_mpc_cost and solve_dual_horizon_mpc, 327–end evaluate_tube_ecbf_margin and project_tube_ecbf_safety, and t1d-control/src/controller.py | Comparator design, delayed asymmetric receding-horizon control and suspension projection. |
| §5.5, §6.4 Tables 11–13 | t1d-unified/src/cid_meal_observer.py:253–end CIDSelfIDObserver (reset, step, _update_cid_kinematics, _step_shadow_insulin), conformal_mpc.py:16–113, 124–585, 587–end (downside calibration, costs, evaluate/project_conformal_tube_ecbf), controller.py:73–end | Trimmed observer and controller extended for explicit plasma reconstruction, counterfactual prognosis and safety-limited infusion. Alternative estimators permitted. |
| §6.1–6.6, Table 14, §7 | t1d-unified/src/sim_harness.py ClinicalProfile, ControllerInput, StressConfig, run_episode, t1d-unified/verify_unified.py | Five-minute causal boundary, stress families, replay. Reduced seven-state deterministic phantoms replace the external 13-state simglucose evaluation. No regulatory or clinical performance claim. |

## Reuse boundaries

- `environment/physiology.py` retains the upstream midpoint integration and clinical parameter constructor. The class is renamed and the JIT disk cache disabled. Descriptive and provenance text was stripped.
- `environment/observer.py` keeps the state initialization, sensitivity prior and meal injection through the variance term. `environment/controller.py` adapts profile construction, the input type and the causal observer call. Both expose fixed edit boundaries unchanged across Round 0 and Round 1. `tests/bench.py` uses the exact upstream `magni_risk_array` and `kovatchev_risk` bodies from `t1d-unified/src/metrics.py`.
- Round 1 grounds its structural hardening directly in §5.5 and `t1d-unified/src/sim_harness.py` (`STRESS_SUITE` and `run_episode`): latent patient-specific insulin and gut kinetics (`tau_i`, `tau_m`) and time-varying fasting basal equilibrium (`u_basal(t)`), an exact 2-step pump actuation delay pipeline (`pump_delay_steps=2`), delayed and overestimated meal announcements (`carb_announce_delay_steps`, `carb_announce_scale`), biphasic meals, wider acute sensitivity transitions (`[0.55, 1.65] F`), variable-duration and ramping-recovery compression lows, single-tick glitches, and Kovatchev HBGI alongside Magni risk. The Round 1 reference oracle implements a 13-state coupled multi-hypothesis nonlinear filter with 3-state sensor fault tracking and an online parameter-adaptive delayed multi-block MPC. No original patient records or trained models are used.

## Upstream notice retained for the benchmark bundle

MIT License

Copyright (c) 2026 Theo Coleman (BespokeWorks AI)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
