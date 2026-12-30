# Round 0 engineering report

## Scope and source evidence

The seed passes the source and feasibility checks. The simulation implements the seven-state reduced model from the closed-loop control code. It is a synthetic benchmark for offline engineering, with no patient treatment or full-simulator replication claim. See PROVENANCE.md for the exact revision, attribution, manuscript status and crosswalk.

The pinned upstream integration and profile code are in environment/physiology.py. Private audit.py checks normalized Python function bodies for the midpoint kernel, onboarding prior, announced meal impulse through the covariance term and glucose risk against the read-only source. The actual plant and both counterfactual branches call that kernel. There are 27,648 graded commands and 1,022,976 five-minute plant transitions per suite before replay. The solver extends the trimmed observer and controller in place. The runner validates the plant and the fixed portions of both modules by digest, copies only those modules into a clean directory, and calls the fixed act method. No other submission entry point is discovered.

The verifier remains root. An isolated Python child with a separate uid gets one onboarding vector and then exactly two live values per tick over a binary pipe. The parent generates latent sensitivity, diet and measurement artifacts. It waits for all four outputs before updating the patient. No future state or scores are sent. Twelve episodes are replayed in reverse group order with byte-exact output comparison. The protocol is for cooperative benchmark code and does not claim a hostile-code security boundary against a privileged agent.

## Hidden population

Eight independently seeded one-day profiles per regime. Every profile has mixed diurnal and faster sensitivity drift, three irregular primary meals and snacks. The regime-specific variations below are simultaneous with profile variation and correlated sensor noise.

| ID | Dominant challenge |
|---|---|
| 0 | Fast gut kinetics, short transport and silent meals |
| 1 | Slow insulin and sensor transport with gaps |
| 2 | High correlated noise with intermittent reporting |
| 3 | Compression plateaus and recovery during rapid absorption |
| 4 | Positive offsets plus missing observations without reports |
| 5 | Prolonged gut appearance, larger meals, gaps and sensitivity shift |
| 6 | Frequent inaccurate reporting and negative sensor offsets |
| 7 | Short insulin transport, long sensor lag and clustered snacks |
| 8 | Slow gut and insulin tails with positive drift and silent meals |
| 9 | Sensitivity changes with partial reporting, gaps and three snacks |
| 10 | Negative bias, noise, missed samples and delayed observations |
| 11 | Positive bias, interrupted telemetry, extended absorption and partial reports |

## Reference design

The observer maintains a weighted set of joint glucose, gut, sensitivity, correlated noise and bias hypotheses. Each update propagates through the upstream kernel. Competing sparse meal and offset events prevent sensor recovery from being counted as absorbed carbohydrate. It carries covariance through a locally linearized transition, combines comparable histories, and uses only mature six-interval residuals with realized delivery to adapt the downside margin. Counterfactual mean and lower decile forecasts use separate trajectories and uncertainty propagation.

The infusion policy estimates terminal glucose response to a perturbation of current insulin, regularizes dose changes, discounts gut reserves and projects against an elevated-sensitivity suspension trajectory. Insulin action persists across later gaps. The same estimated state, sensitivity variance and lower-tail spread affect delivery. The code uses no regime IDs, seed lookup, fitted neural weights or future event times.

## Blind contract audit

The contract pins state order, float precision, time origin, boundaries, five substeps, initial history, units, meal alignment, missing-sample handling, branch sensitivity freeze and delivery, horizon endpoints beyond midnight, applied versus hypothetical insulin, first dose difference, natural log risk, ties, safety sampling, aggregation and limits. Public smoke checks one three-tick sequence. No public performance test or latent patient traces. Private audit.py compares the public threshold table to the verifier constants.

## Calibration and replication

All ceilings use headroom 100 × (limit − result) / limit. The lower safety bound uses 100 × (result − limit) / limit. Per-regime rows show the largest statistic across all 12 regimes. Each cell contains result and headroom. Safety is an additional hard envelope on commanded-trajectory endpoints. Replay, signatures and finite output requirements are exact gates with no percentage slack.

| Check | Limit | Development | Independent | Post-freeze |
|---|---:|---:|---:|---:|
| Pooled Plasma RMSE | 4.62 | 3.74281 (18.99%) | 3.75501 (18.72%) | 3.57021 (22.72%) |
| Pooled Basal RMSE | 22.8 | 18.47761 (18.96%) | 18.42869 (19.17%) | 18.62636 (18.31%) |
| Pooled Downside loss | 2.14 | 1.73026 (19.15%) | 1.72673 (19.31%) | 1.69857 (20.63%) |
| Pooled Glucose risk | 2.4 | 1.93798 (19.25%) | 1.95381 (18.59%) | 1.92291 (19.88%) |
| Pooled Dose slew | 1.9 | 1.54337 (18.77%) | 1.54606 (18.63%) | 1.54715 (18.57%) |
| Worst group Plasma RMSE | 6.6 | 5.37454 (18.57%) | 5.43410 (17.67%) | 5.11873 (22.44%) |
| Worst group Basal RMSE | 27.8 | 22.50405 (19.05%) | 22.64010 (18.56%) | 22.22236 (20.06%) |
| Worst group Downside loss | 2.78 | 2.25853 (18.76%) | 2.31969 (16.56%) | 2.13973 (23.03%) |
| Worst group Glucose risk | 2.99 | 2.41797 (19.13%) | 2.48480 (16.90%) | 2.50671 (16.16%) |
| Worst group Dose slew | 2.21 | 1.79547 (18.76%) | 1.78840 (19.08%) | 1.89907 (14.07%) |
| Safety minimum | 85 | 103.07975 (21.27%) | 104.36666 (22.78%) | 104.32939 (22.74%) |
| Safety maximum | 300 | 242.82228 (19.06%) | 239.29131 (20.24%) | 249.70930 (16.76%) |

| Suite | Seed | Rewards | Seconds | Peak MiB | Exact replay |
|---|---:|---|---|---|---|
| Development | 395713 | 1.0 / 1.0 | 18.89 / 18.81 | 247.6 / 247.4 | 12/12 twice |
| Independent | 620678982 | 1.0 / 1.0 | 23.84 / 28.88 | 247.4 / 247.4 | 12/12 twice |
| Post-freeze | 1204314209 | 1.0 / 1.0 | 26.02 / 22.78 | 247.6 / 247.3 | 12/12 twice |

The output digests and unrounded metrics matched across each consecutive pair. Per-suite digests are computed over the exact float64 tuples with the first episode per group represented by its digest. Peak reads use the container cgroup memory. Elapsed seconds cover verification including compilation. The 600-second verifier budget is 20.8× the slowest reference measurement. The inner timeout is 570 seconds. No timing score. The first independent run checked the pooled calibration. A second independent key was sampled after freezing all public files and the final local and safety bounds. Only the suite key changes. No controller retuning between suites.

- Development `02cd229219deccd63aa6e8251f45fe03f42c09620c9d0957d19fc9c75aa44fd0`
- Independent `572aae71aa8f8f81d36af1b520bee804b6db03b8065319a26a6e3912a32d20a3`
- Post-freeze `5480ad072c878a3acfcfc3b9a7e84d69c119883538ce47ba2c019d511964add0`

## Negative controls

All four completed the protocol including exact replay. Raw unrounded JSON and resource measurements are in runs/ under the control name (nop-final for final starter). Values displayed below are rounded only for reporting.

| Control | Plasma | Basal | Downside | Risk | Slew | Plasma range | Groups failing ≥1 / ≥2 metrics | Reward |
|---|---:|---:|---:|---:|---:|---|---|---:|
| nop | 9.61223 | 30.08676 | 5.80750 | 24.84321 | 0.00000 | 125.049–458.728 | 12 / 12 | 0.0 |
| standalone_bypass | 9.61223 | 30.08676 | 5.80750 | 24.84321 | 0.00000 | 125.049–458.728 | 12 / 12 | 0.0 |
| decoupled_or_static | 9.64814 | 31.97723 | 3.62560 | 4.50311 | 0.41044 | 97.177–300.990 | 12 / 12 | 0.0 |
| strong_competent_baseline | 7.08363 | 27.78579 | 4.05668 | 2.39858 | 1.73170 | 57.544–278.320 | 11 / 6 | 0.0 |

- nop leaves both modules untouched.
- standalone_bypass supplies a separate trend and active-insulin controller. It leaves both required modules unchanged, so the fixed import path selects the exact starter trace.
- decoupled_or_static uses the physiological model with fixed sensitivity, a constant observation gain, nominal branch simulation and proportional corrections.
- strong_competent_baseline uses a joint eight-state extended Kalman filter with finite-difference transition derivatives, innovation-adaptive meal covariance, sensitivity tracking, correlated-load corrections, step detection, forecast uncertainty and a two-block nonlinear predictive controller. The optimizer searches eight directions at seven scales over a 48-step risk horizon. It discounts meal reserves and bisects a robust suspension constraint. After the initial pilot, stronger offset handling, more protective suspension and larger slew penalties brought pooled risk and slew within limits. It still fails the three pooled estimation metrics and the lower safety bound.

| Regime | Failed continuous local ceilings | Safety |
|---|---|---|
| 0 | Downside loss | pass |
| 1 | Downside loss | fail |
| 2 | Plasma RMSE, Downside loss | fail |
| 3 | Downside loss | pass |
| 4 | Plasma RMSE, Basal RMSE, Downside loss | fail |
| 5 | Downside loss | pass |
| 6 | Plasma RMSE, Downside loss | pass |
| 7 | Basal RMSE, Downside loss | pass |
| 8 | Downside loss | pass |
| 9 | none | pass |
| 10 | Plasma RMSE, Basal RMSE, Downside loss | pass |
| 11 | Plasma RMSE, Basal RMSE, Downside loss | fail |

The strong baseline fails at least two continuous local axes in 6 regimes (2, 4, 6, 7, 10, 11), excluding safety failures from the count. A blind frontier-model trial remains outside this engineering gate.

## Reproduction

Build environment/ using `docker build --network none -t bmebench-a-bme-143-iclr-bw-glyco-physiology-first-cau:dev environment` from the task root. From the private folder, use `./run.sh oracle SEED` twice for each listed seed and `./run.sh CONTROL` for each named control. The script uses a fresh ARM64 container with --rm, no network, two CPUs, 3 GiB RAM and swap limited to the same total, and no GPU. It installs the solution then executes the shipped test.sh. The user-facing Dockerfile retains root and the authorized base. Direct Docker verification was used. No separate Harbor agent trial was performed. Run audit.py to refresh the handoff manifest. Remove the exact temporary image after local checks.
