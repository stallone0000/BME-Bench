# Round 0 engineering report

## Execution path

The read-only source links and exact section mapping are in PROVENANCE.md. The pinned repository implements causal intervention and response analysis. Its external patient simulator is separate. This exercise implements the resting adult T1D equations in a local C++ phantom. It evaluates test-time safety under patient shift. It does not train a policy or claim clinical validity.

Each controller runs in a separate CPU process from the verifier and receives only a recorded day followed by sequential observations. Upstream Shield.apply validates clock continuity and dispatches a ForecastRequest through _forecast. A 25-way finite joint logit adjustment then determines the executed dose. Shield.record_action advances history only after a measured outcome. Both editable methods are required. Immutable bridge, model and upstream interface checks run before simulation. The harness uses the original paired response summary for both pure action strata. A detached alternative entry point fails even with working solver code.

The verifier integrates 13 states at one-minute resolution. It couples nonlinear gut transit, plasma/tissue exchange, delayed insulin dynamics, circadian sensitivity and interstitial sensing. Twelve parameter families each contain eight independent patients. They include fast food with slow depot uptake, inverse mismatch, opposing intestinal and gastric rates, high and low sensitivity, lag extremes and phase changes. All see drifting colored noise, compression, missing readings and shifted meal timing. Each suite has 13,824 feedback ticks and 115,200 paired forced paths of 24 samples each. Diagnostic input errors are shared within each grid. Live interventions use exact input amounts. The verifier recomputes the paths and the actual plasma outcomes separately.

The oracle compiles a vectorized batch interface to RK4, fits a constrained physical response from executed history and updates the fit as observations arrive. A robust first fit identifies transient artifacts. Conditional innovations from a smooth plus short-memory covariance separate sensor drift from pharmacodynamics. The same patient state supplies the forecast and a four-hour control objective with asymmetric penalties. Immediate action competes with future bolus timings. Hard feasibility is checked separately. Supplemental food and intervention count carry costs.

## Frozen verification

The final ARM64 image used the designated base with no additional installs. All runs were network-disabled, limited to two CPUs and 3 GiB with no swap allowance above that cap. From the benchmark root, run the private validation script to build the designated tag and invoke fresh disposable containers. The test command records wall time separately from the solver installation. Logs with suffixes dev.1, dev.2, unseen.1, unseen.2 and *.final record the final task. An independent seed (8051997) was reserved until after calibration on development and pilot data. The default seed is 631762. Each pair matched exactly for all printed regimes, bounds, faults, pooled values and maxima. Runtime and memory are diagnostic only.

| Run | Reward | test.sh seconds | 600 s multiple | Cgroup peak MiB | Worker max RSS MiB | Plasma range |
|---|---:|---:|---:|---:|---:|---:|
| Development 1 | 1.0 | 77.179 | 7.77× | 337.2 | 567.6 | 75.81–208.23 |
| Development 2 | 1.0 | 52.194 | 11.50× | 337.3 | 566.5 | 75.81–208.23 |
| Independent 1 | 1.0 | 82.888 | 7.24× | 337.5 | 564.4 | 80.29–206.21 |
| Independent 2 | 1.0 | 48.821 | 12.29× | 337.4 | 566.0 | 80.29–206.21 |

Cgroup peak is the kernel's memory.peak in that run. Worker RSS includes shared library pages and has a different accounting basis. All checks used CPU only. Zero gate or safety violations were allowed and zero occurred in all four runs. The binary integration and coverage gates passed in full. No fractional slack applies to such gates.

## Calibration

Headroom is 100 × (limit − value) / limit. Each regional entry is the largest of twelve regime means for that axis. Averages are over episode scores. Smaller is better throughout.

| Lock | Quantity | Limit | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Absolute RMSE | 3.72 | 2.976689 | 19.98% | 2.857239 | 23.19% |
| Pooled | Insulin response MAE | 0.5 | 0.401877 | 19.62% | 0.386902 | 22.62% |
| Pooled | Food response MAE | 1.65 | 1.338301 | 18.89% | 1.341148 | 18.72% |
| Pooled | Risk | 0.89 | 0.696169 | 21.78% | 0.710011 | 20.22% |
| Pooled | CV (%) | 14.8 | 11.684282 | 21.05% | 11.817679 | 20.15% |
| Pooled | Intervention components | 4.85 | 3.854167 | 20.53% | 3.864583 | 20.32% |
| Worst | Absolute RMSE | 4.75 | 3.777912 | 20.47% | 3.983713 | 16.13% |
| Worst | Insulin response MAE | 0.74 | 0.612842 | 17.18% | 0.542788 | 26.65% |
| Worst | Food response MAE | 2.2 | 1.770582 | 19.52% | 1.789891 | 18.64% |
| Worst | Risk | 2.35 | 1.894156 | 19.40% | 1.708487 | 27.30% |
| Worst | CV (%) | 27.4 | 22.274793 | 18.71% | 21.204320 | 22.61% |
| Worst | Intervention components | 6.2 | 5.000000 | 19.35% | 5.000000 | 19.35% |

All six pooled axes meet the 15–24% band on both suites. The largest independent margins on the additional per-regime safeguards are 26.65% on bolus response and 27.30% on risk. Both remain below 28%. The development limits were left frozen for the independent run.

## Controls

The untouched workspace fails the forecast hook check. The sidecar control installs the complete numerical baseline under another package and redirects the bridge while leaving both original modules unchanged. The static control uses population physics for forecasts with a separate trend, IOB and announced-meal correction rule. The strong control uses bounded multistart robust nonlinear least squares on the full seven-parameter system, removes repeated sensor samples, refits twice during feedback and uses the same physical grid, safety gates, four-hour objective and delayed bolus competition as the oracle. It is a full numerical controller. It fits raw errors without the oracle's sensor covariance and compression treatment.

| Control | Reward | Pooled RMSE / insulin / food / risk / CV / burden | Result |
|---|---:|---|---|
| nop | 0.0 | Not scored | integration failure at forecast |
| standalone_bypass | 0.0 | Not scored | integration failure at bridge.py |
| decoupled_or_static | 0.0 | 25.733296 / 5.758282 / 8.057159 / 2.290663 / 16.565020 / 5.885417 | failed Absolute RMSE, Insulin response MAE, Food response MAE, Risk, CV (%), Intervention components |
| strong_competent_baseline | 0.0 | 7.794105 / 1.505587 / 1.912459 / 0.796144 / 12.359467 / 3.927083 | failed Absolute RMSE, Insulin response MAE, Food response MAE |

The strong baseline exceeded at least two regional ceilings in 12 of 12 regimes. No rejection depended on a timing comparison.

| Regime | RMSE | Insulin | Food | Risk | CV | Burden | Failed local metrics |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 11.457982 | 1.093034 | 1.943809 | 2.120945 | 23.289805 | 5.125 | Absolute RMSE, Insulin response MAE |
| 2 | 5.932386 | 1.806145 | 1.912805 | 0.30397 | 7.797437 | 3.25 | Absolute RMSE, Insulin response MAE |
| 3 | 7.59618 | 1.479994 | 1.843624 | 0.429232 | 10.435139 | 3.875 | Absolute RMSE, Insulin response MAE |
| 4 | 6.775384 | 1.734895 | 2.447415 | 0.830276 | 10.714715 | 3.875 | Absolute RMSE, Insulin response MAE, Food response MAE |
| 5 | 9.282491 | 1.485196 | 2.013907 | 0.877895 | 15.472694 | 3.25 | Absolute RMSE, Insulin response MAE |
| 6 | 8.460962 | 1.488669 | 1.455224 | 0.897358 | 11.540666 | 4.875 | Absolute RMSE, Insulin response MAE |
| 7 | 7.886544 | 1.782594 | 1.90819 | 0.401904 | 9.720141 | 3.0 | Absolute RMSE, Insulin response MAE |
| 8 | 8.710717 | 1.83994 | 1.984787 | 1.356485 | 16.004586 | 4.75 | Absolute RMSE, Insulin response MAE |
| 9 | 6.780953 | 1.281628 | 1.922909 | 0.957807 | 15.909508 | 4.375 | Absolute RMSE, Insulin response MAE |
| 10 | 7.706081 | 1.510377 | 1.999889 | 0.640738 | 9.446737 | 4.25 | Absolute RMSE, Insulin response MAE |
| 11 | 5.694616 | 1.168724 | 2.018765 | 0.410617 | 10.089358 | 3.0 | Absolute RMSE, Insulin response MAE |
| 12 | 7.244962 | 1.395851 | 1.498189 | 0.326499 | 7.892817 | 3.5 | Absolute RMSE, Insulin response MAE |

## Contract review

The public contract fixes midnight origin, pre-input sampling, post-step safety checks, one-minute projection, executed history, counter rollover, normalized features, scheduled meal overlap and forecast continuation past the end of feedback. Sorted candidate rows and physical score indices are separate. Stable ties, thresholds at equality, rescue precedence, empty lookahead, missing-value behavior and all aggregation denominators are explicit. The smoke script only checks the interface. No hidden cases or diagnostic paths are packaged in the public workspace. The four controls are empirical evidence of discrimination. No external solver trial was performed.
