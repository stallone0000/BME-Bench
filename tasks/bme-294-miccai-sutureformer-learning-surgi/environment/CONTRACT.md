# Endoscopic needle forecasting contract

## Scope

Predict the continuation of one rigid half-circle needle drive in a moving bench phantom. The endpoint of interest is the leading tip. Only observations through the cut and independent calibration recordings from the same setup are available. Predict the apparent tip in the camera frame, including apparent tissue motion. Each movie is independent. Use only its own input row. No state, estimates or statistics may carry across movies or batches. No files beyond the workspace and standard installed software are needed. Do not inspect the verifier or other processes, use the network, modify the runtime or replace the supplied execution path.

Edit **both** `guidance_extrapolation.py` and `model.py` in place. The other supplied Python files must remain byte-for-byte unchanged. Additional helper modules are allowed. The evaluator calls the imported functions, never a standalone executable or a saved trajectory file. Use deterministic CPU inference with at most two threads and stay within 3 GiB including the harness. The entire run has a 600 second timeout. Use the installed packages. Do not require a training phase at evaluation time. The only public check is `python3 smoke.py`. It exercises shapes and finiteness on one idealized record.

## Bench and sensors

The camera uses weak perspective with square pixels. The native grid has width 1264 and height 902. Integer coordinates refer to pixel centers, starting at the top left, x right and y down. A radius in the drive plane projects to at most its calibrated pixel length. The drive plane has fixed but unknown tilt, image orientation and handedness per movie. Its projected minor-to-major ratio lies between 0.45 and 1. The curved shank trails the advancing tip by half a turn. The whole needle rotates about its center. A fixed tissue texture translates at constant image velocity up to 2 pixels/frame. The needle center also oscillates relative to that tissue along an unknown fixed axis, one sinusoidal cycle over the entire recording, peak excursion at most 4 pixels from the mean. Initial phase, motion direction and pose are unknown. There are no cut-induced changes in the dynamics.

Calibration recordings show independent drives of the same needle in a frontoparallel jig. The origin is the center of rotation, in camera-equivalent pixels, axes right and down. The tip starts on the positive x axis and turns toward positive y. Jig tracks have small independent localization noise (about 0.15 pixel standard deviation per component). Radius is 24–30 pixels. The commanded total rotation is about 2–3 radians and the rate varies smoothly, with possible substantial slowing or speeding up during contact. The jig and test stroke share a nominal angular program and clock. Their individual loads cause small differences in angular gain (within 7 percent of nominal) and smooth deviations in progress (up to 0.05 radian in addition to gain). The tracks are separate repetitions. No correspondence to a particular demonstration index is implied.

The tissue is textured red-brown. The shank is a bright, slightly blue metallic curve about three pixels thick. Exposure, blur, sensor noise, transient tool occlusion and small specular reflections affect its appearance. The drive stays within the image. No shaft or tissue labels are provided.

## Clock, observations and padding

Frame zero is the first keyframe. There are nine equally spaced keyframes including the last frame. Consecutive frames are one time unit apart. Keyframe spacing s is 2 or 3 frames. Total length L is 8s+1. The cut includes either the third or sixth keyframe. For N observed frames, the last observation is at N−1 and the H=L−N predictions cover N through L−1, inclusive. Prediction index k starts at zero. Future keyframes have k+1 divisible by s. Each hidden batch contains eight movies. The smoke batch has one. Lengths can differ inside a batch.

Observed keyframe centers are true image coordinates rounded independently to nearest integer, ties to even. Between them the annotation track is a coordinate-wise natural cubic spline through **observed pins only**, evaluated at integer frame times and rounded the same way. There is no extrapolated annotation. Each RGB crop depicts the actual bench at that time, even when the annotation differs from the true position. The crop spans offsets −64 through +63 along both axes relative to the annotation, with black padding outside the native image. Index [64,64] corresponds to the annotated center.

For every crop, the fourth channel marks all observed annotations in that crop's coordinates, including observations later than the crop time but never after the cut. A keyframe writes 1, an intermediate annotation writes 0.9. Only in-crop centers are written, in time order, with later writes replacing earlier ones at the same pixel. The background starts at zero. A centered 3×3 maximum filter follows, with reflection at edges. All movie data are available together at the cut. No new frames arrive during prediction.

## Inference API

The unmodified `stream.py` builds batches via `collate.py`. The evaluator constructs one `Navigator()` and calls it in eval mode under torch inference mode. All tensors are on CPU. Inputs are read-only. B denotes batch size, T the largest N, P the largest H and M the largest L in the batch. All sequences are right-padded with zero to the corresponding maximum. Coordinates used by the evaluator are normalized componentwise by (1263,901). Squared distances in this normalized space differ from pixel distances.

* `Navigator.encode_observation(images, coords, obs_mask)` receives float32 [B,T,4,128,128] with RGB divided by 255 and the confidence channel, float32 [B,T,2] normalized annotation centers, and bool [B,T] with True for valid frames. Return a per-row context of your design.
* `generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context)` receives the same coordinates, mask and images, int64 [B] horizons H, float32 [B,24,M,2] **unnormalized** calibration tracks and the context above. Return float32 [B,P,2] normalized goals in [0,1], one for each future frame. Use the observation and calibration data to produce the guidance. Its valid length is H. Its padding is ignored.
* `Navigator.predict_step(z_ctx, current_pos, guidance_pos, step_ratio)` receives that same context, normalized float32 [B,2] current positions and goals at k, and float32 [B,1] ratios k/H. Return a pair of finite float32 tensors, direction logits [B,9] and magnitudes [B,1] in [0,0.05]. Every active step must use the supplied navigation loop. It begins at the final observed annotation. All rows are called P times. Inactive rows have ratio zero and a frozen current position. Their outputs are ignored. Reset recurrent state for every new batch. Keep stdout reserved for the binary stream.

The engine applies softmax over the nine logits. The first eight unit vectors in normalized coordinates are up, northeast, right, southeast, down, southwest, left and northwest. Diagonals have components of absolute value 1/√2. The ninth action has zero vector. The increment is the probability-weighted vector sum times the magnitude. The engine adds it to the current normalized position and clips components to [0,1] after each step. The verifier independently replays the trace in float32 and requires agreement within 0.001 pixel per component. Only active outputs count. All active values must be finite. The predicted step length must never exceed 13 pixels, and the change between successive predicted step vectors must never exceed 8 pixels/frame². These are simulator operating limits.

## Scoring

Hidden truth is the continuous, unrounded projected tip trajectory sampled at frame times. It includes drive motion and all translation. Distance is Euclidean in native pixels unless otherwise specified. No temporal alignment, translation correction or post hoc rounding is applied. Let p₀ be the final annotation, q₀ the corresponding true tip, and pᵢ, qᵢ the replayed and true positions at future step i=1,…,H. Write vᵢ=pᵢ−pᵢ₋₁ and wᵢ=qᵢ−qᵢ₋₁. The first velocity therefore includes uncertainty from the last pin. No earlier velocity is used.

* ADE is the mean of ‖pᵢ−qᵢ‖ over future keyframes i=s,2s,…,H. FDE is the last such distance.
* FD is the discrete Fréchet distance between the two future keyframe subsequences. Minimize the largest paired distance along any order-preserving coupling from the first pair to the last. Each move advances either index or both by one. Exclude the cut.
* Velocity error is the mean of ‖vᵢ−wᵢ‖ over all H future steps, in pixels/frame.
* Acceleration error is the mean of ‖(vᵢ−vᵢ₋₁)−(wᵢ−wᵢ₋₁)‖ for i=2,…,H in pixels/frame².
* Direction Brier score is the mean over H of the **sum** of squared differences between the nine replay probabilities and the one-hot expert action. Convert wᵢ to float32 and divide componentwise by (1263,901). Norm below 10⁻⁶ gives idle. Otherwise use maximum cosine similarity to the eight moving actions, with the smallest index winning a tie. This target uses the true previous position even at the first step.

Each movie has equal weight. There are 12 hidden regimes with 96 movies each. Each regime contains equal numbers of both cuts at both spacings. Compute arithmetic means per regime and separately across all movies. Every ceiling is inclusive. Values are compared without rounding. FDE is an additional per-regime check. Reward is 1 only when all interface, integration, motion, pooled and per-regime checks pass, and 0 otherwise.

| Error | Pooled ceiling | Ceiling in every regime |
|---|---:|---:|
| ADE (px) | 0.994 | 1.114 |
| FD (px) | 1.490 | 1.682 |
| Velocity (px/frame) | 0.230 | 0.249 |
| Acceleration (px/frame²) | 0.186 | 0.218 |
| Direction Brier | 0.220 | 0.242 |
| FDE (px) | — | 1.540 |
