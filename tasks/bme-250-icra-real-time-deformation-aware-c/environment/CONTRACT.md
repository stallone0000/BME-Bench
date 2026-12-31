# Closed-loop retinal phantom

## Submission and lifetime

Edit **both** `oct_point_cloud.py` and `ros_depth_control.py`. The verifier copies only these two changed Python sources, the original `pipeline.py` and the original `geometry.py` to an isolated working directory. All four must be regular files, never symlinks. Keep the two supplied base files byte-identical. Use the supplied class interfaces and inherited cloud construction. The grader runs Python 3 with installed CPU packages, no network and no writable project files. No additional source files, file or device I/O, subprocesses, outside state, stdout, process inspection, harness changes or access to test data or scoring code. No cross-insertion learning or dependence on test order. Use deterministic computation. The total verification budget is 600 seconds. The sum of Linux peak resident sizes of the grader and submission process must be ≤ 3 GiB.

A fresh `Loop(target_depth, max_vel)` creates one `ROSDepthControl(target_depth, max_vel)` and one empty shared `state` dictionary per insertion. Every observation constructs a new `OctPointCloud` from that volume. For each tick the pipeline calls, in order,

1. `cloud.find_needle_tip(frame, state)` returns `(x,z)` at the current exposure.
2. `cloud.inpaint_layers(tip, frame, state)` returns `(ilm,rpe)` at the current tip location. Only those two surface values are required.
3. `controller.update_insertion_velocity(current_depth, tip, layers, frame, state)` returns a scalar speed along the shaft. The pipeline supplies both estimates as float pairs and calculates `current_depth = (z-ilm)/(rpe-ilm)` without clipping. Negative values are valid.

Return finite float-convertible numbers in µm, with 0 ≤ x ≤ 1272, 0 ≤ z ≤ 1338 and 0 ≤ ilm < rpe ≤ 1338. All distances below use µm and speeds use µm/s. Outputs are continuous, without rounding or snapping. Use observations through the current tick only. No ground truth, score or subsequent scan is sent during a decision.

## Observation geometry

`self.seg_volume` is a read-only uint8 array indexed [slice, depth, column], shape (5,224,160). All indices start at zero. Pixel centres are at y = 25(slice − 2), z = 6 depth increasing into tissue, x = 8 column increasing in the direction of insertion. All slices represent the same instant. This is a crop with no padding, wrapping or implied continuation at edges. Label 0 is background, 1 the cannula top, 2 ILM and 3 RPE. Depth index 0 is always background. Each voxel carries one label. For each nonzero label separately, the inherited `needle_points`, `ilm_points` and `rpe_points` contain the first (smallest depth index) hit per ray as integer [slice,depth,column] rows, ordered by slice then column. Missing hits have no row. `depth_map(2)` and `depth_map(3)` give 5 × 160 depth indices with zero for missing data. A first hit can be false.

The reference tip is the distal end of the top trace in the central plane y = 0. Its unknown initial x is in [350,440] and z in [350,440]. The shaft is straight and aligned at 45 degrees. At x behind the tip the ideal central trace has unit dz/dx. At y = ±25 the top is 12 µm deeper at equal x and ends 10 µm earlier in x. The outer planes miss the metal. Ideal terminal columns are rounded to nearest with ties to even. Surface depths are likewise sampled to nearest after noise, with valid depth indices limited to [1,223]. Traces can be broken, truncated, obscured or accompanied by isolated or coherent false returns. There is no guarantee that the true tip has a label. Travel is exact, with no rotation or shaft flex. The tip and the target refer to continuous coordinates even between columns.

The tissue starts unloaded. Smooth sloped layers, several hundred µm apart, move together axially with superposed local indentation. Pressure at the tip can carry the ILM along with the tool before penetration. The loading footprint spans tens to hundreds of µm. The deeper interface responds with different amplitude and lag. Puncture occurs when the tip first reaches the insertion's unknown rupture depth relative to the **unindented** moving ILM at that x (within 60–155 µm). Penetration then stays latched. Tissue relaxes over multiple updates, depending on recent speed, and may still drift during the hold. Geometry, compliance, motion and observation errors are latent. Expect shaft shadows with extra loss beyond the bevel, correlated displacement errors, incorrect interface patches, random omissions, and bursts of distal loss. The labels are measurements, with no prescribed interpolation or extrapolation of missing data.

## Clock and actuator

`Frame(tick, travel, pending, target, vmax)` uses integer tick k starting at zero and real-valued cumulative travel along the shaft, speed already queued, desired fraction p (0.4 or 0.6), and shaft speed ceiling (300 or 400). The last two equal the constructor parameters and stay constant. Exposure k is at k Δ, Δ = 0.115 seconds, after all previous intervals. Initial travel and pending are zero.

* A decision v must satisfy 0 ≤ v ≤ vmax. During k to k+1 the old pending speed w executes for one full interval. Travel increases by w Δ and x and z each increase by w Δ / √2. Tissue updates at that endpoint. The queue for the following interval becomes v. No command can cancel the pending motion.
* A positive decision requests another observation. Exactly zero is an irreversible stop request and must be issued by tick 31 inclusive. There is no pause or retraction. For a stop at tick K the last pending motion still executes, ending at K+1. There are no further calls. Three complete stationary intervals follow. Hold errors are measured at K+2, K+3 and K+4 only.
* The safety tests use true surfaces at the true tip, y = 0, evaluated at the indicated discrete endpoints. At every endpoint from 1 through K+4 the RPE minus tip depth must be at least 65 µm. Penetration must have occurred by K+1. Each absolute hold error must be ≤ 65 µm. No sub-tick interpolation is tested. A safety violation, invalid output, missing stop, exception, timeout or failed integration gives reward zero.

## Grading

There are 12 hidden regimes. Ten have 64 insertions each and two have 144 each, for 928 insertions total. Each regime includes all four p and vmax combinations equally often. For any tick let X,Z denote true tip coordinates and I,R the true ILM and RPE depths there. The anatomical goal is G = I + p(R − I). The signed hold error is e = Z − G, positive when too deep. Use the following definitions for each insertion.

| Quantity | Per-insertion value | Pooled ceiling | Each regime ceiling |
| --- | --- | ---: | ---: |
| Tip distance (µm) | Mean of √((x−X)² + (z−Z)²) over calls | 4.15 | 5.78 |
| Layer error (µm) | Mean of (abs(ilm−I) + abs(rpe−R))/2 over calls | 4.15 | 4.90 |
| Hold error (µm) | Mean of abs(e) over the three hold samples | 10.85 | 12.65 |
| Deep excursion (µm) | Mean of max(0,e)² over the three hold samples, square root **after aggregation** | 7.85 | 11.12 |
| Duration ratio | (K+1) Δ vmax / (√2 (G₀−Z₀)), with initial gap strictly positive | 1.65 | 1.73 |

Calls include ticks 0 through K, both endpoints included. Average per-insertion values with equal weights within each regime. The pool is the equally weighted mean of the 12 regime means. Only after these averages, take the square root of the deep excursion value separately for each regime and for the pool. Compare in double precision without rounding, with equality accepted. Duration includes the initial queued interval and ends on physical stop, excluding hold. Reward is 1 only if all five pooled ceilings, all 60 regime ceilings and all integration and safety requirements hold. Otherwise it is 0.
