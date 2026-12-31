# Role A engineering and validation record

## What is executed

The CPU task extends the supplied offline simulation to counterfactual closed-loop control. Each suite has 12 regimes × 4 independent cohorts × (8 donors + 8 recipients). Across 768 unique synthetic users it runs 768 client updates, 48 server updates and 384 paired comparisons (768 trajectories) in total, each with 1200 commands. Inputs are envelope-domain EMG at 60 Hz. No recordings, network, hardware acquisition, pretrained weights or GPU are needed.

The immutable client prefix calls the upstream gap operator and aligns the next-frame label. The original server aggregation is live in the starter. The two editable class methods produce the only decoders that can reach the actuator. The solution replaces both methods. The verifier pins the data path and invokes the original cost_l2 on the hidden feedback-dependent features for both velocity scores. The independent script control gets exactly the same regime results as the untouched starter. See PROVENANCE.md and the companion source notice.

The numerical check in a-controls/check_math.py passed in the clean image. It compares the gradient against a central directional difference, checks the starter aggregation and label shift, verifies the full integration and loss on returned signals, and tests that two decoders under identical disturbances see the same initial inputs until the feedback delay elapses and then receive different signals.

Eight donor workers, eight recipient workers and a server worker exchange only fixed-size numeric arrays with the driver. No deployment inputs enter their API. Each participant is a fresh instance. Process separation limits normal data flow, with the no-side-channel rules also part of the contract. This is not an adversarial operating-system sandbox.

## Inference and trade-offs

Guided practice partly suppresses an unknown motion axis. Accessory muscle activity can make unstable contacts look informative. During deployment, affected contacts instead convey correlated movement disturbances. Intended movement modulates the next envelope through delayed feedback, 15-frame integration and fatigue. Changing the model changes its future input. Replaying a fixed test recording would omit this effect.

The reference estimates electrode reliability from temporal differences and fits a robust forward recruitment map conditional on common activation. Donors transmit decoders from smoothed circumferential modes to limit individual signatures. Aggregation operates in the corresponding forward coordinates with conservative free-tracking gain. On new devices the observed excitation matrix determines the pull toward that template. The inverse suppresses tonic and common-mode components on retained electrodes. A constant, uninformative public fixture falls back to a conservative differential or the supplied prior.

Increasing gain improves pursuit but amplifies noisy motion. Electrode rejection reduces bursts at the expense of directional coverage. Personalization helps assisted users but individual donor detail increases upload variation. Spread is a geometric specificity proxy. The benchmark does not establish biometric anonymity, clinical safety or equivalence to human results.

## Validation

The ARM64 image `bmebench-a-bme-327-ieeetnsre-federated-learning-in-of:dev` was built from the authorized base. The private `run` and `validate` scripts launch disposable, offline, 2-CPU containers with a 3 GiB cgroup limit and all four requested thread variables at two. Client BLAS pools are further limited to one thread each. The development suite uses the production reward script. After validation the temporary image was removed and no task containers remained. The blind suite runs the identical verifier with a different root seed. Every run starts with a fresh workspace. For each suite the two verification passes agree on every printed numeric regime, pooled and safety value, excluding resource telemetry.

Pilot seeds 371, 806317 and 690638510 informed development. The first reference used channel scale alone and gave only 7.86% worst-tail headroom on 690638510. The revision uses clipped inter-electrode correlation of common-mode corrected second differences to reject unstable groups, even at sites with relatively small amplitude. The worst tail on that pilot dropped from 10.9464 to 8.6050 cm/s. The final root seed 412588382 was generated after fixing the algorithm and ceilings. The blind suite draws new subjects, placements, trajectory phases, guidance directions and disturbance histories across the same regime families. Each seed is expanded with the regime and cohort indices. Peak bytes come from the container memory controller. Runtime ratios use the Harbor 600 s timeout.

| Suite and seed | Rewards | Seconds | Peak MiB | Timeout factor at slowest |
|---|---|---|---|---|
| Development 371 | 1.0 / 1.0 | 53.43 / 37.7 | 361.6 / 361.7 | 11.23× |
| Blind 412588382 | 1.0 / 1.0 | 50.41 / 44.28 | 361.4 / 361.2 | 11.90× |

### Continuous and safety gates

Headroom is 100 × (ceiling − observed) / ceiling. Each cell gives the loss and its percentage below the ceiling. Worst uses the largest of the 12 regime means, independently for each column. Speed and the normalized screen extent are per-frame maxima across both deployments. The screen dimensions are fixed physical bounds.

| Gate | Ceiling | Development | Blind |
|---|---:|---:|---:|
| pooled Cold | 7.98 | 6.594501 (17.36%) | 6.607957 (17.19%) |
| pooled Personal | 3.39 | 2.751564 (18.83%) | 2.718798 (19.80%) |
| pooled Tracking | 4.48 | 3.655691 (18.40%) | 3.639985 (18.75%) |
| pooled Roughness | 0.307 | 0.248284 (19.13%) | 0.250175 (18.51%) |
| pooled Tail | 8.62 | 7.015517 (18.61%) | 6.809278 (21.01%) |
| pooled Spread | 0.254 | 0.205921 (18.93%) | 0.208928 (17.74%) |
| worst Cold | 8.92 | 7.335540 (17.76%) | 7.020312 (21.30%) |
| worst Personal | 4.2 | 3.508281 (16.47%) | 3.423855 (18.48%) |
| worst Tracking | 4.73 | 3.881902 (17.93%) | 3.850056 (18.60%) |
| worst Roughness | 0.36 | 0.294052 (18.32%) | 0.277644 (22.88%) |
| worst Tail | 11.05 | 9.119993 (17.47%) | 8.495772 (23.12%) |
| worst Spread | 0.329 | 0.260889 (20.70%) | 0.260873 (20.71%) |
| safety Speed | 26 | 21.077183 (18.93%) | 19.981453 (23.15%) |
| safety Screen extent | 1 | 0.546135 (45.39%) | 0.598990 (40.10%) |

Each successful suite has 816/816 finite float64 decoder outputs of shape (2,64) in the allowed norm range, zero speed or boundary violations, 72/72 regime and 6/6 pooled comparisons passing. All use the fixed source prefixes and cost module. The binary gates have no continuous margin.

### Controls on the development suite

All four controls ran the complete verifier. The nop setup leaves the workspace unchanged after running the public smoke check. The standalone implementation provides an independent ridge decoder and a weight mean outside the class path. The static control fits conventional regularized least squares independently. The strong implementation uses robust channel glitch handling, fourth-power noise weighting, circumferential second differences, a shared prior, vector Huber reweighting, blocked three-way validation of five regularization levels with tail and effort penalties, and a robust iterative server center. It runs to completion. Scripts and unrounded-comparison outcomes are in a-controls/ and logs/.

| Control | Reward | Cold | Personal | Tracking | Roughness | Tail | Spread | Regimes missed | Regimes missing ≥2 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 13.180154 | 13.180237 | 6.595044 | 0.001413 | 22.849724 | 0.708403 | 12 | 12 | 16.97 |
| standalone_bypass | 0.0 | 13.180154 | 13.180237 | 6.595044 | 0.001413 | 22.849724 | 0.708403 | 12 | 12 | 12.18 |
| decoupled_or_static | 0.0 | 7.630546 | 12.838078 | 7.209624 | 0.917088 | 31.392101 | 0.677778 | 12 | 12 | 13.92 |
| strong_competent_baseline | 0.0 | 6.459406 | 4.956066 | 4.427386 | 0.468373 | 12.421816 | 0.551582 | 12 | 12 | 107.48 |

The strong baseline misses these regime ceilings. Labels denote the dominant perturbation alongside shared placement, accessory recruitment and delayed feedback variability.

| Index | Stress | Missed axes |
|---:|---|---|
| 0 | Mixed placement | personal, roughness, tail, spread |
| 1 | Rotation | personal, roughness, tail, spread |
| 2 | Subject gain | personal, roughness, tail, spread |
| 3 | Contact gain | personal, roughness, tail, spread |
| 4 | Coactivation | personal, roughness, spread |
| 5 | Impulse bursts | personal, roughness, tail, spread |
| 6 | Contact lift | personal, roughness, spread |
| 7 | Feedback delay | personal, roughness, spread |
| 8 | Fatigue | personal, roughness, tail, spread |
| 9 | Directional support | personal, tracking, roughness, tail, spread |
| 10 | Combined gain and faults | personal, roughness, tail, spread |
| 11 | Combined delay and support | personal, tracking, roughness, tail, spread |

### Contract and scope audit

The contract pins the array order and wrap, origin, units, sampling instants, calibration endpoints, Vplus convention, pre-command error, feedback history, final screen check, percentile interpolation, equality, per-cohort weighting and communication access. It publishes the disturbance families while withholding generation parameters. One public shape check is present. The simulator limits are benchmark choices. These controls measure discrimination against the specified approaches. No independent frontier-agent attempt was conducted.
