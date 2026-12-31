# Endoscopic needle forecasting contract

## Scope

Predict the continuation of one rigid half-circle needle drive in a moving bench phantom. The endpoint of interest is the leading tip. Only observations through the cut and independent calibration recordings from the same setup are available. Predict the apparent tip in the camera frame, including apparent tissue motion. Each movie is independent. Use only its own input row. No state, estimates or statistics may carry across movies or batches. No files beyond the workspace and standard installed software are needed. Do not inspect the verifier or other processes, use the network, modify the runtime or replace the supplied execution path.

Edit **both** `guidance_extrapolation.py` and `model.py` in place. CONTRACT.md and the other supplied Python files must remain byte-for-byte unchanged. Additional helper modules are allowed. The evaluator calls the imported functions, never a standalone executable or a saved trajectory file. Use deterministic CPU inference with at most two threads and stay within 3 GiB including the harness. The entire run has a 600 second timeout. Use the installed packages. Do not require a training phase at evaluation time. The only public check is `python3 smoke.py`. It exercises shapes and finiteness on one idealized record.

## Bench and sensors

The camera uses weak perspective with square pixels. The native grid has width 1264 and height 902. Integer coordinates refer to pixel centers, starting at the top left, x right and y down. A radius in the drive plane projects to at most its calibrated pixel length. The drive plane has fixed but unknown tilt, image orientation and handedness per movie. Its projected minor-to-major ratio lies between 0.45 and 1. The curved shank trails the advancing tip by half a turn. The whole needle rotates about its center. A fixed tissue texture translates at constant image velocity up to 2 pixels/frame. The unloaded needle center also oscillates relative to that tissue along an unknown fixed axis, one sinusoidal cycle over the entire recording, peak excursion at most 4 pixels from the mean. Initial phase, motion direction and pose are unknown. There are no cut-induced changes in the dynamics.

### Fixture and load

Each movie comes with a new bench setup, a set of 24 separate calibration strokes in a frontoparallel jig, and one drive in a tilted plane. They share a needle, command clock, fixture response and sensor mounting. Each stroke has a different preload. Its effect can be much larger than the variation between repeats at the same preload. There is no matching demonstration index or global load calibration.

Jig coordinates are camera-equivalent pixels. The first axis points along the initial radius to the tip. The second points in the initial direction of positive rotation. The two axes appear as right and down in the jig. Each calibration stroke supplies two synchronous tracks.

* The radius vector runs from the instantaneous center to the tip. It starts at (R,0) with R between 24 and 30 pixels. Localization noise has standard deviation 0.15 pixel per component.
* The center displacement is the additional translation due to contact, relative to the unloaded center, resolved in those **fixed** jig axes. Its measurement noise has standard deviation 0.09 pixel per component. Neither calibration track includes the test camera's tissue translation or sinusoidal motion.

In the drive view the same unknown linear projection A maps both jig axes to image space. Its singular values are 1 and the minor-to-major ratio above. With C the unloaded center, d the drive's own contact displacement and θ its angular progress, the true image tip is C + A(d + R(cos θ, sin θ)). Shank points have the same center with angle θ−α for 0≤α≤π. Only the calibration repetitions have measured d and radius vectors.

Nominal travel is 2–3 radians with smooth changes of rate. Engagement and release can cause transient slowing, persistent lag, extra advance, lateral yield and partial or reversing recoil. Their timing and relative strengths vary across fixtures. The response to preload is smooth over much of the working range, with nonlinear interactions, saturation and repetition noise. Onset and release can jitter. The load contribution can reach about 0.6 radian and 14 pixels per jig axis. On top of that, individual angular gains can differ from unity by up to 7 percent with smooth residuals up to 0.05 radian. There is no discontinuity tied to the cut.

Immediately before **each** stroke a standardized indentation pulse is recorded by three strain bridges. Samples 0–6 are at rest, 7–13 under indentation and 14–20 back at rest. Readings are in signed instrument units. Mounting, gain and cross-axis mixing are common within this setup. Offsets and approximately linear baseline drift vary independently by stroke and channel. The load-induced change is typically of order one unit, with noise of order 0.04 and occasional large impulsive errors. No bridge data from the drive itself or post-cut observations are available.

The tissue is textured red-brown. The shank is a bright, slightly blue metallic curve about three pixels thick. Exposure, blur, sensor noise, transient tool occlusion and small specular reflections affect its appearance. The drive stays within the image. No shaft or tissue labels are provided.

## Clock, observations and padding

Frame zero is the first keyframe. There are nine equally spaced keyframes including the last frame. Consecutive frames are one time unit apart. Keyframe spacing s is 2 or 3 frames. Total length L is 8s+1. The cut includes either the third or sixth keyframe. For N observed frames, the last observation is at N−1 and the H=L−N predictions cover N through L−1, inclusive. Prediction index k starts at zero. Future keyframes have k+1 divisible by s. Scored batches contain eight movies. The smoke test and independence checks also use singletons. Lengths can differ inside a batch.

Observed keyframe centers are true image coordinates rounded independently to nearest integer, ties to even. Between them the annotation track is a coordinate-wise natural cubic spline through **observed pins only**, evaluated at integer frame times and rounded the same way. There is no extrapolated annotation. Each RGB crop depicts the actual bench at that time, even when the annotation differs from the true position. The crop spans offsets −64 through +63 along both axes relative to the annotation, with black padding outside the native image. Index [64,64] corresponds to the annotated center.

For every crop, the fourth channel marks all observed annotations in that crop's coordinates, including observations later than the crop time but never after the cut. A keyframe writes 1, an intermediate annotation writes 0.9. Only in-crop centers are written, in time order, with later writes replacing earlier ones at the same pixel. The background starts at zero. A centered 3×3 maximum filter follows, with reflection at edges. All movie data are available together at the cut. No new frames arrive during prediction.

## Inference API

The unmodified `stream.py` builds batches via `collate.py`. The evaluator constructs one `Navigator()` (a torch.nn.Module) and calls it in eval mode under torch inference mode. All tensors are on CPU. Inputs are read-only. B denotes batch size, T the largest N, P the largest H and M the largest L in the batch. All sequences are right-padded with zero to the corresponding maximum. Coordinates used by the evaluator are normalized componentwise by (1263,901). Squared distances in this normalized space differ from pixel distances.

* `Navigator.encode_observation(images, coords, obs_mask)` receives float32 [B,T,4,128,128] with RGB divided by 255 and the confidence channel, float32 [B,T,2] normalized annotation centers, and bool [B,T] with True for valid frames. Return a per-row context of your design.
* If defined, `Navigator.condition_on_probe(z_ctx, probe, displacement)` runs immediately after encoding. Return the context that both remaining calls will receive. Float32 probe [B,25,21,3] contains the 24 pre-drive calibration pulses in demonstration order followed by the test pulse at index 24. Float32 displacement [B,24,M,2] contains the jig center displacements in pixels, in the same order and on the same clock as the calibration radius vectors. Omitting the hook leaves context unchanged and discards these inputs.
* `generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context)` receives the same coordinates, mask and images, int64 [B] horizons H, float32 [B,24,M,2] **unnormalized** calibration radius vectors and the context above. Return float32 [B,P,2] normalized goals in [0,1], one for each future frame. Use the observation and calibration data to produce the guidance. Its valid length is H. Its padding is ignored.
* `Navigator.predict_step(z_ctx, current_pos, guidance_pos, step_ratio)` receives that same context, normalized float32 [B,2] current positions and goals at k, and float32 [B,1] ratios k/H. Return a pair of finite float32 tensors, direction logits [B,9] and magnitudes [B,1] in [0,0.05]. Every active step must use the supplied navigation loop. It begins at the final observed annotation. All rows are called P times. Inactive rows have ratio zero and a frozen current position. Their outputs are ignored. Reset recurrent state for every new batch. Keep stdout reserved for the binary stream.

The engine applies softmax over the nine logits. The first eight unit vectors in normalized coordinates are up, northeast, right, southeast, down, southwest, left and northwest. Diagonals have components of absolute value 1/√2. The ninth action has zero vector. The increment is the probability-weighted vector sum times the magnitude. The engine adds it to the current normalized position and clips components to [0,1] after each step. The verifier independently replays the trace in float32 and requires agreement within 0.001 pixel per component. Only active outputs count. All active values must be finite. The predicted step length must never exceed 13 pixels, and the change between successive predicted step vectors must never exceed 8 pixels/frame². These are simulator operating limits.

## Integration checks

The smoke process must print `Interface OK` and exit successfully within 60 seconds. A separate batch of probes must complete in 120 seconds. The torch intra-op thread count must be at most two. The memory check sums the peak resident sizes (Linux VmHWM) of the streaming worker and verifier, with a 3072 MiB ceiling. The overall 600 second limit includes initialization and all checks.

Inputs must remain unchanged. For active outputs the largest absolute component difference on repeated calls or fresh instances must be at most 0.0001, measured in pixels for positions and in returned units for guidance and traces. Permuting rows or running a singleton must leave positions and action traces unchanged within 0.001 in those units. Trace means the nine raw logits followed by magnitude.

Guidance must depend on the recorded jig paths and the policy must steer in response to guidance. Two sensitivity checks use a mixed batch. Rotating the calibration radius vectors toward increasing angle by 0.40 t/(M−1) radians at frame t must change at least one active normalized goal component by more than 0.0001 in absolute value. Adding (0.025,−0.025) to the first goal and clipping to [0,1] must change at least one normalized step component by more than 0.0001 before position clipping, with the same starting state.

## Scoring

Hidden truth is the continuous, unrounded projected tip trajectory sampled at frame times. It includes drive motion and all translation. Distance is Euclidean in native pixels unless otherwise specified. No temporal alignment, translation correction or post hoc rounding is applied. Let p₀ be the final annotation, q₀ the corresponding true tip, and pᵢ, qᵢ the replayed and true positions at future step i=1,…,H. Write vᵢ=pᵢ−pᵢ₋₁ and wᵢ=qᵢ−qᵢ₋₁. The first velocity therefore includes uncertainty from the last pin. No earlier velocity is used.

* ADE is the mean of ‖pᵢ−qᵢ‖ over future keyframes i=s,2s,…,H. FDE is the last such distance.
* FD is the discrete Fréchet distance between the two future keyframe subsequences. Minimize the largest paired distance along any order-preserving coupling from the first pair to the last. Each move advances either index or both by one. Exclude the cut.
* At each future keyframe compute longitudinal error eᵢ = (pᵢ−qᵢ)·wᵢ/max(‖wᵢ‖,10⁻⁶), using the incoming single-frame vector in pixels. Positive values indicate advance along the true image motion.
* Advance cost is FD + max(0, maxᵢ eᵢ) over those keyframes. Landing cost is FDE + 2 max(0,−e_H). These penalize excessive advance during traversal and shortfall at completion separately.
* Velocity error is the mean of ‖vᵢ−wᵢ‖ over all H future steps, in pixels/frame.
* Acceleration error is the mean of ‖(vᵢ−vᵢ₋₁)−(wᵢ−wᵢ₋₁)‖ for i=2,…,H in pixels/frame².
* Direction Brier score is the mean over H of the **sum** of squared differences between the nine replay probabilities and the one-hot expert action. Convert wᵢ to float32 and divide componentwise by (1263,901). Norm below 10⁻⁶ gives idle. Otherwise use maximum cosine similarity to the eight moving actions, with the smallest index winning a tie. This target uses the true previous position even at the first step.

Each movie has equal weight. There are four hidden fixture regimes with 768 movies each, each spanning the visual conditions above. Each regime contains equal numbers of both cuts at both spacings. Compute arithmetic means of the six costs per regime and separately across all movies. Every ceiling is inclusive. Values are compared without rounding. Reward is 1 only when all interface, integration, motion, pooled and per-regime checks pass, and 0 otherwise.

Regimes describe the dominant mechanical response. The regime label is hidden. ADE, landing and advance are in pixels, velocity in pixels/frame, acceleration in pixels/frame² and Brier is unitless.

| Scope | ADE | Landing | Advance | Velocity | Acceleration | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 1.2849 | 3.3119 | 2.7824 | 0.3307 | 0.2677 | 0.2286 |
| Early yield | 1.3435 | 3.4760 | 2.8100 | 0.3236 | 0.2506 | 0.2319 |
| Late drag | 1.2482 | 3.1800 | 2.6534 | 0.3039 | 0.2417 | 0.2273 |
| Elastic recoil | 1.3579 | 3.6645 | 3.0657 | 0.3920 | 0.3367 | 0.2414 |
| Shear retention | 1.2860 | 3.2506 | 2.7700 | 0.3279 | 0.2619 | 0.2311 |
