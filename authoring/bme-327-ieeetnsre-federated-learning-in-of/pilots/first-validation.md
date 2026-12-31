# Role A engineering and validation record

## What is executed

The CPU task extends the supplied offline simulation to counterfactual closed-loop control. Each suite has 12 regimes × 4 independent cohorts × (8 donors + 8 recipients). Across 768 unique synthetic users it runs 768 client updates, 48 server updates and 768 paired-arm trajectories in total, each with 1200 commands. Inputs are envelope-domain EMG at 60 Hz. No recordings, network, hardware acquisition, pretrained weights or GPU are needed.

The immutable client prefix calls the upstream gap operator and aligns the next-frame label. The original server aggregation is live in the starter. The two editable class methods produce the only decoders that can reach the actuator. The solution replaces both methods. The verifier pins the data path and invokes the original cost_l2 on the hidden feedback-dependent features for both velocity scores. The independent script control gets exactly the same regime results as the untouched starter. See PROVENANCE.md and the companion source notice.

Eight donor workers, eight recipient workers and a server worker exchange only fixed-size numeric arrays with the driver. No deployment inputs enter their API. Each participant is a fresh instance. Process separation limits normal data flow, with the no-side-channel rules also part of the contract. This is not an adversarial operating-system sandbox.

## Inference and trade-offs

Guided practice partly suppresses an unknown motion axis. Accessory muscle activity can make unstable contacts look informative. During deployment, affected contacts instead convey correlated movement disturbances. Intended movement modulates the next envelope through delayed feedback, 15-frame integration and fatigue. Changing the model changes its future input. Replaying a fixed test recording would omit this effect.

The reference estimates electrode reliability from temporal differences and fits a robust forward recruitment map conditional on common activation. Donors transmit decoders from smoothed circumferential modes to limit individual signatures. Aggregation operates in the corresponding forward coordinates with conservative free-tracking gain. On new devices the observed excitation matrix determines the pull toward that template. The inverse suppresses tonic and common-mode components on retained electrodes. A constant, uninformative public fixture falls back to a conservative differential or the supplied prior.

Increasing gain improves pursuit but amplifies noisy motion. Electrode rejection reduces bursts at the expense of directional coverage. Personalization helps assisted users but individual donor detail increases upload variation. Spread is a geometric specificity proxy. The benchmark does not establish biometric anonymity, clinical safety or equivalence to human results.

## Validation

The exact requested ARM64 image tag was built from the authorized base. The private run and validate scripts launch disposable, offline, 2-CPU containers with a 3 GiB cgroup limit and all four requested thread variables at two. Client BLAS pools are further limited to one thread each. Dev uses the production reward script. The other suites run the identical verifier with a different root seed. Every run starts with a fresh workspace. The two verification passes agree on every printed numeric regime, pooled and safety value, excluding resource telemetry.

The first independent set informed the final choice of ceilings. A third root seed was drawn after freezing the limits. Each seed is expanded with the regime and cohort indices. Peak bytes come from the container memory controller. Runtime ratios use the Harbor 600 s timeout.

| Suite and seed | Rewards | Seconds | Peak MiB | Timeout factor at slowest |
|---|---|---|---|---|
| Development 371 | 1.0 / 1.0 | 54.71 / 53.51 | 363.7 / 363.9 | 10.97× |
| Independent 806317 | 1.0 / 1.0 | 48.27 / 55.36 | 365.5 / 363.8 | 10.84× |
| Blind 690638510 | 1.0 / 1.0 | 61.5 / 53.55 | 363.7 / 363.9 | 9.76× |

### Continuous and safety gates

Headroom is 100 × (ceiling − observed) / ceiling. Each cell gives the loss and its percentage below the ceiling. Worst uses the largest of the 12 regime means, independently for each column. Speed and the normalized screen extent are per-frame maxima across both deployments. The screen dimensions are fixed physical bounds.

| Gate | Ceiling | Development | Independent | Blind |
|---|---:|---:|---:|---:|
| pooled Cold | 7.98 | 6.545475 (17.98%) | 6.455632 (19.10%) | 6.629058 (16.93%) |
| pooled Personal | 3.665 | 3.060350 (16.50%) | 2.962625 (19.16%) | 3.076897 (16.05%) |
| pooled Tracking | 4.52 | 3.701085 (18.12%) | 3.667666 (18.86%) | 3.717060 (17.76%) |
| pooled Roughness | 0.374 | 0.316514 (15.37%) | 0.300144 (19.75%) | 0.314557 (15.89%) |
| pooled Tail | 9.8 | 8.289144 (15.42%) | 7.907128 (19.32%) | 8.458421 (13.69%) |
| pooled Spread | 0.28 | 0.226383 (19.15%) | 0.234001 (16.43%) | 0.233383 (16.65%) |
| worst Cold | 8.92 | 7.295387 (18.21%) | 7.234007 (18.90%) | 6.969339 (21.87%) |
| worst Personal | 4.45 | 3.691918 (17.04%) | 3.598883 (19.13%) | 3.763404 (15.43%) |
| worst Tracking | 4.77 | 3.902558 (18.19%) | 3.899861 (18.24%) | 3.941260 (17.37%) |
| worst Roughness | 0.463 | 0.391189 (15.51%) | 0.356189 (23.07%) | 0.394719 (14.75%) |
| worst Tail | 11.88 | 10.022409 (15.64%) | 9.226753 (22.33%) | 10.946449 (7.86%) |
| worst Spread | 0.352 | 0.272881 (22.48%) | 0.297354 (15.52%) | 0.261009 (25.85%) |
| safety Speed | 28 | 21.103865 (24.63%) | 22.405796 (19.98%) | 22.301650 (20.35%) |
| safety Screen extent | 1 | 0.548200 (45.18%) | 0.564055 (43.59%) | 0.545453 (45.45%) |

Each successful suite has 816/816 finite float64 decoder outputs of shape (2,64) in the allowed norm range, zero speed or boundary violations, 72/72 regime and 6/6 pooled comparisons passing. All use the fixed source prefixes and cost module. The binary gates have no continuous margin.

### Controls on the development suite

The standalone implementation provides an independent ridge decoder and a weight mean outside the class path. The static control fits conventional regularized least squares independently. The strong implementation uses robust channel glitch handling, fourth-power noise weighting, circumferential second differences, a shared prior, vector Huber reweighting, blocked three-way validation of five regularization levels with tail and effort penalties, and a robust iterative server center. It runs to completion. Scripts and unrounded-comparison outcomes are in a-controls/ and logs/.

| Control | Reward | Cold | Personal | Tracking | Roughness | Tail | Spread | Regimes missed | Regimes missing ≥2 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 13.180154 | 13.180237 | 6.595044 | 0.001413 | 22.849724 | 0.708403 | 12 | 12 | 16.08 |
| standalone_bypass | 0.0 | 13.180154 | 13.180237 | 6.595044 | 0.001413 | 22.849724 | 0.708403 | 12 | 12 | 11.12 |
| decoupled_or_static | 0.0 | 7.630546 | 12.838078 | 7.209624 | 0.917088 | 31.392101 | 0.677778 | 12 | 12 | 18.91 |
| strong_competent_baseline | 0.0 | 6.459406 | 4.956066 | 4.427386 | 0.468373 | 12.421816 | 0.551582 | 12 | 11 | 113.86 |

The strong baseline misses these regime ceilings. Labels denote the dominant perturbation alongside shared placement, accessory recruitment and delayed feedback variability.

| Index | Stress | Missed axes |
|---:|---|---|
| 0 | Mixed placement | personal, roughness, spread |
| 1 | Rotation | roughness, tail, spread |
| 2 | Subject gain | personal, roughness, tail, spread |
| 3 | Contact gain | spread |
| 4 | Coactivation | personal, spread |
| 5 | Impulse bursts | personal, roughness, tail, spread |
| 6 | Contact lift | roughness, spread |
| 7 | Feedback delay | personal, roughness, spread |
| 8 | Fatigue | personal, roughness, tail, spread |
| 9 | Directional support | personal, tracking, tail, spread |
| 10 | Combined gain and faults | personal, tail, spread |
| 11 | Combined delay and support | personal, tail, spread |

### Contract and scope audit

The contract pins the array order and wrap, origin, units, sampling instants, calibration endpoints, Vplus convention, pre-command error, feedback history, final screen check, percentile interpolation, equality, per-cohort weighting and communication access. It publishes the disturbance families while withholding generation parameters. One public shape check is present. The simulator limits are benchmark choices. These controls measure discrimination against the specified approaches. No independent frontier-agent attempt was conducted.
