# Forearm array interface

## What runs

A cohort consists of eight donors and eight other people from the same montage family. Each recording is private to one client. Each client gets a fresh object, with no retained state across calls. There is one synchronous communication round.

1. The harness calls `Client().execute_training_loop(s, reference, position, prior)` independently on each donor with a zero prior. Each call returns a local decoder for upload.
2. `Server().execute_FL_loop(weights)` receives the eight uploads in donor order, stacked on axis 0. Its result is the shared decoder G.
3. Each new client gets its own guided recording and a copy of G as prior. The same client entry point now returns a personalized decoder P that stays local.
4. The verifier independently deploys G and P on each of the eight new users. The two runs share a reference, physiology and exogenous disturbances. Their movements affect their subsequent muscle signals. No deployment data, reference preview or post-deployment update is available to the learner.

### Editable source

Replace the body of `Client.train_model(self)` and implement aggregation in `Server.agg_local_weights(self)`. Each method assigns `self.w`. You may keep a supplied update if it suits your design. The verifier checks the exact file bytes through the colon of each named method signature, inclusive. Leave that prefix and all of `cost_funcs.py` unchanged. Put any extra imports inside the methods. You may append helper methods or functions after the editable bodies or add importable Python helper files under /workspace. Preserve the original classes and entry points. Use ordinary numerical Python, with deterministic CPU execution and no dependence on evaluation order.

* Client fields are `self.s`, `self.F`, `self.V`, `self.global_w` and `self.w`. The latter two start as the prior and its copy. Positions and references enter through the fixed gap conversion. Only the resulting labels are stored.
* Server field `self.chosen_clients_lst` contains eight records, each with `w` and `learning_batch=1200`. The server receives no signals or labels.
* Inputs are finite NumPy float64 arrays. Every output must be a finite NumPy float64 array of shape (2,64), with Frobenius norm in [1e-8,40]. Rows are horizontal and vertical velocity in cm/s per unit envelope. Columns retain sensor order. These are actual linear decoders. Do not encode auxiliary messages, raw observations or identifiers in weights.
* Separate processes host each participant slot and the server. Workers may be reused across unrelated cohorts. Do not retain information between invocations, access other processes, use files or streams for communication, inspect the verifier, alter the harness or depend on hidden identities or seeds. Leave standard output to the harness. No network, model downloads or GPU. The entire suite has a 560 s execution allowance within the 600 s verification window on two CPUs. Budget at most 3 GiB total memory including workers. Keep imports light.

## Samples and calibration

All times are local to one 20 s recording. Frames k=0,…,1199 are sampled at k/60 seconds. The origin is screen center in cm, with x right and y up. `reference` and `position` are (2,1200) arrays at these instants. `s` is (64,1200) in normalized linear envelope units [0,2.5], already rectified, smoothed and downsampled. Channel 16r+c is row r=0,…,3 from proximal to distal and circumferential contact c=0,…,15. Column 15 neighbors 0 in the same row. Rows do not wrap. There is no missing-value sentinel. Zero is a valid reading.

`V[:,k] = 2 (reference[:,k] − position[:,k])` in cm/s. The nominal calibration pairs are `F[:,k] = s[:,k]` and `V[:,k+1]` for k=0,…,1198, exactly the convention in the supplied loss. There is no initial target pair for V at 0, no target after frame 1199 and no wrap or padding to complete a pair. The full recording is available before the update. This alignment defines the observed labels, without guaranteeing a fixed physiological phase. Calibration positions reflect guidance. In particular the new user's support can suppress most motion error along an unknown oblique axis.

### Signal domain

The input is a synthetic high-density surface EMG envelope. Subjects within a cohort share a broadly smooth, circumferential pattern of muscle tuning. Array orientation, handedness of the coordinate mapping and overall sensitivity can change between cohorts. People differ in muscle recruitment, electrode gain, rest tone and placement. At working levels, a signed change around tonic activity is approximately linear in the two components of intended motion. Filtering has a nominal 250 ms window. Activity also includes co-contraction, small timing differences, sensor noise, clipping, transient lifts and contact spikes.

Some sites pick up accessory muscles and motion together. They may show strong directional modulation during support, correlated short fluctuations across nonadjacent sites and extra noise. During free tracking that directional contribution can disappear while rapid motion artifacts and slower baseline excursions at the same sites grow substantially. Individual contact failures can change location between trials. Neither site reliability nor the amount of guidance is labeled. Users can fatigue. No exact inverse or synthesis parameters are supplied.

## Deployment and boundaries

Each trial starts with a stationary cursor at the origin and zero pretrial motor history. There are T=1200 commands, indexed k=0,…,1199. The target R combines two random-phase tones per axis at 0.10 and 0.25 Hz horizontally and 0.15 and 0.35 Hz vertically, with respective amplitudes 6 and 3 cm on each axis and a linear onset multiplier min(k/60,1). Each frame uses the position Y[k] before applying its command. The desired gap-closing velocity U[k] is 2 (R[k] − Y[k]) cm/s, with no deadband. It occupies column k+1 of the verifier's label array, whose dummy column zero is discarded.

The simulated user recruits muscles from delayed, temporally averaged gap commands with varying gain and disturbances. Only present and past commands affect this response. For envelope S[k], the deployed velocity is v[k] = W S[k] and Y[k+1] = Y[k] + v[k]/60. W is fixed for the whole trial. The verifier never clips velocities, wraps positions or resets the cursor to rescue a trajectory.

**Hard safety gates** apply to every user in both deployments. Euclidean speed must stay at or below 26 cm/s. All positions including Y[T] must stay in [−36,36] × [−24,24] cm. A single violation fails the suite. These are simulator limits for this task.

## Binary score

Each of 12 hidden regimes contains four independent cohorts. Within one cohort use the following six losses, all lower is better. RMS of vectors means the square root of the arithmetic mean of squared Euclidean lengths over users and frames, with no division by coordinate count. All eight test users count equally.

| Loss | Per-cohort statistic | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Cold | RMS(v − U) using G, cm/s | 7.98 | 8.92 |
| Personal | RMS(v − U) using P, cm/s | 3.39 | 4.20 |
| Tracking | RMS(R − Y) using P at k=0,…,1199, cm | 4.48 | 4.73 |
| Roughness | RMS(v[k] − v[k−1]) using P at k=1,…,1199, cm/s per frame | 0.307 | 0.360 |
| Tail | 99th percentile of the 9600 lengths of v − U using P, cm/s | 8.62 | 11.05 |
| Spread | RMS distance of normalized donor weights from their centroid | 0.254 | 0.329 |

For tail, sort ascending retaining duplicates and linearly interpolate between floor and ceiling at zero-based index 0.99(9600−1). No difference crosses a trial boundary. For spread, divide each upload by its own Frobenius norm, take their arithmetic mean M without renormalizing, then compute the square root of the mean of the eight squared Frobenius distances to M. Spread measures variation available in transmitted weight directions. It is a proxy for subject specificity and provides no formal privacy guarantee.

Average each statistic arithmetically over four cohorts for a regime, then over all 12 regimes for the pooled value. Do not concatenate samples between cohorts or take another square root. All 72 regime comparisons and all six pooled comparisons must pass, together with all interface and safety gates. Comparisons include equality using unrounded float64 values. Success earns 1.0 and any failure earns 0.0.
