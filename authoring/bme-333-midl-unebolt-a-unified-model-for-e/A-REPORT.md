# Round 0 engineering report

## Execution path

The solver extends the retained patch encoder and multi-region decoder in place. The verifier checks SHA-256 of the immutable prefixes, instantiates the pristine atlas in its own process and accepts only the two ordered latent drives from the submission worker. The same original sigmoid gate, regional table, residual adapter and separate linear heads determine both clean phantom BOLD and the scored reconstruction. There is no submitted prediction file or externally supplied connectivity. Scalar calibration and a fixed timing assumption cannot identify the heterogeneous phase and envelope responses when montage drift changes the mixture between recordings.

One subject provides 375 + 435 real-valued seconds at 26 × 200 samples per second. A suite covers 60 independent subjects, 25200 scored frames and 806400 regional outputs. Patches are independently permuted for query encoding and windows independently permuted for translation. Subset checks and full-frame redecoding constrain the execution path. These checks test compliant implementations and do not constitute an isolation boundary against malicious code. No raw reference measurement enters the worker.

The reference uses weighted spatial inversion with contact evidence from high frequencies and leverage-corrected residuals. Two tapers feed the retained magnitude transform. Noise-corrected envelope contrast and band-limited phase coordination are fitted jointly through a vectorized form of the frozen atlas using smooth causal filters, regularization across views and deterministic quasi-Newton optimization. Final inference always uses the original regional loop. The physical challenge is to suppress contact artifacts without deleting local synchrony, preserve spatial patterns while tracking activity and reproduce both long and short connectivity. See PROVENANCE.md for the paper-to-source map and differences from the full learned system.

## Acceptance margins

Headroom is 100 × (limit − measured error) / limit, calculated before rounding. Each row displays error and headroom. The first stress draw prompted a small revision of three worst-case limits after its spatial margin was 14.98%. No pooled cap, solution code or phantom was changed. The confirmation draw was held out until the final limits were fixed. All 12 regimes use independent subject, activity, cap, interference and measurement realizations on each draw.

|Lock|Axis|Cap|Development 15917|Stress 64372991 under final caps|Confirmation 813204|
|---|---|---:|---:|---:|---:|
|pooled|Amplitude|0.107|0.0869327 (18.75%)|0.0869431 (18.74%)|0.0889247 (16.89%)|
|pooled|Temporal|0.01335|0.0107623 (19.38%)|0.0108813 (18.49%)|0.0109962 (17.63%)|
|pooled|Spatial|0.0139|0.0112081 (19.37%)|0.0112459 (19.09%)|0.0111168 (20.02%)|
|pooled|Scan FC|0.024|0.0194622 (18.91%)|0.0192155 (19.94%)|0.0199040 (17.07%)|
|pooled|Local FC|0.0625|0.0504291 (19.31%)|0.0502640 (19.58%)|0.0506878 (18.90%)|
|worst|Amplitude|0.126|0.1027932 (18.42%)|0.0971409 (22.90%)|0.1015511 (19.40%)|
|worst|Temporal|0.0175|0.0137103 (21.66%)|0.0142099 (18.80%)|0.0148307 (15.25%)|
|worst|Spatial|0.0186|0.0146515 (21.23%)|0.0155166 (16.58%)|0.0153810 (17.31%)|
|worst|Scan FC|0.0278|0.0220200 (20.79%)|0.0233346 (16.06%)|0.0228842 (17.68%)|
|worst|Local FC|0.073|0.0590759 (19.07%)|0.0568331 (22.15%)|0.0589015 (19.31%)|

Every oracle run passed shape, dtype, finite-value, batch independence, absolute drive, BOLD amplitude and per-frame and per-minute variance checks on all 60 subjects. The binary structural and safety checks have zero permitted violations. Strongest-quarter F1 is diagnostic only. The worst lock uses componentwise maxima of regime means.

## Docker evidence

The dev image was built from the authorized ARM64 base with the prescribed tag. Harbor 0.28.0 accepted the task directory and reported zero GPUs. No compose file or added packages. Runs used check.sh, with networking disabled, two CPUs, a 3 GiB cgroup, two-thread environment variables, no GPU and automatic removal. Times include the installer and test entry point rounded to whole seconds. Peaks are cgroup memory. Each digest covers every emitted drive byte in scan order. The fresh logs use the slightly stricter initial caps. The dev and confirm logs use the final verifier. Only the root seed differs in stress/confirm.py.

|Suite|Rewards|Seconds|Peak MiB|SHA-256 shared by both runs|
|---|---|---|---|---|
|dev|1.0, 1.0|27, 30|1006.1, 999.3|`65216063fecf8c4533449bcc977636badc6df4b6f9fd94344b94c1ecf7ca37c6`|
|fresh|1.0, 1.0|46, 29|1001.5, 1001.7|`6bb41580df1c13317d2f6dd0c99d103fccd0d29a59af216dc9d996131454d9f4`|
|confirm|1.0, 1.0|27, 29|999.4, 991.9|`4c83917ed827e74f1deef2d22ab8c2175502e67c823f974807918276d0b5bd9e`|

The 600 second verifier allowance is 13.04 times the slowest complete reference run. The measurement covers both processes. The task uses a deterministic simulated acquisition, with no patient data or clinical validation.

## Controls

The standalone script installs an independent band-power/coherence ridge predictor with its own entry point. The required modules remain unchanged, so the verifier sees the same constant output as the starter. The static control uses robust source estimates and a common response. The strong solver performs joint field projection with iterative Huber electrode weights, Hann analysis, background correction, signed coherency and log band ratio. It fits 16 distinct regularized causal filters and intercepts via full-batch L-BFGS through the exact nonlinear decoder. No control reads the case generator. All scripts are in a-controls and all individual measurements are in their corresponding logs.

|Control|Reward|Hard failure or pooled errors in contract order|Regimes over any cap|Regimes over at least two caps|
|---|---:|---|---:|---:|
|nop|0.0|Degenerate BOLD at first subject|—|—|
|standalone_bypass|0.0|Degenerate BOLD at first subject|—|—|
|decoupled_or_static|0.0|0.30463890, 0.11526870, 0.13379420, 0.08188980, 0.16532500|12|12|
|strong_competent_baseline|0.0|0.12936346, 0.02472225, 0.02447397, 0.02909136, 0.07516744|10|9|

### Strong solver by regime

|Regime|Amplitude|Temporal|Spatial|Scan FC|Local FC|Exceeded worst limits|
|---|---:|---:|---:|---:|---:|---|
|rest_drift|0.1097892|0.0153886|0.0154109|0.0236576|0.0634818|None|
|pulse_train|0.1136438|0.0184800|0.0200465|0.0261311|0.0706056|Temporal, Spatial|
|frontal|0.1106528|0.0179480|0.0175356|0.0249275|0.0607872|Temporal|
|lead_loss|0.1178023|0.0190732|0.0199044|0.0251721|0.0660840|Temporal, Spatial|
|cable_motion|0.1519563|0.0297594|0.0311977|0.0322924|0.0848224|Amplitude, Temporal, Spatial, Scan FC, Local FC|
|fast_response|0.1190677|0.0233135|0.0230611|0.0280750|0.0757088|Temporal, Spatial, Scan FC, Local FC|
|delayed|0.1116492|0.0166310|0.0163512|0.0262970|0.0627713|None|
|low_snr|0.1328765|0.0250923|0.0248522|0.0280607|0.0798836|Amplitude, Temporal, Spatial, Scan FC, Local FC|
|rebound|0.1132507|0.0206576|0.0201048|0.0246900|0.0676453|Temporal, Spatial|
|myogenic|0.1920210|0.0511155|0.0466228|0.0428149|0.1078654|Amplitude, Temporal, Spatial, Scan FC, Local FC|
|line_surge|0.1130549|0.0182054|0.0172762|0.0281028|0.0685331|Temporal, Scan FC|
|mixed_task|0.1665972|0.0410025|0.0413243|0.0388752|0.0938208|Amplitude, Temporal, Spatial, Scan FC, Local FC|

The control study demonstrates discrimination against these implementations. It does not measure a blind frontier-agent success rate. The public fixture only checks interface compatibility. Both zero-based clocks, scan boundaries, allowed history, units, signs, graph edges, local blocks, threshold equality and diagnostic ties are specified in the contract.
