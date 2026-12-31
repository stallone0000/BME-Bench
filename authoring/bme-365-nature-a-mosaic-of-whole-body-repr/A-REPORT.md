# Role A validation

## Scope and mechanism

Stage 0 passed. See PROVENANCE.md for the paper version, evidence and line-level mapping. The target is an offline extension of the bilateral arm population analysis in Fig. 5. The official repository includes a native Python implementation of its central marginalization. The experiment starts after threshold extraction, uses no participant recordings and makes no clinical performance claim. No GPU, proprietary tools, weights, installation or internet access are required.

Each recording presents 256 attempts from 16 conditions on a 64-channel array. The 20 ms observations include pre-Go data, censored contacts, Poisson shot noise, drift, correlated background, gain changes and local bursts. A latent switch can reverse arm or action. A shared onset shifts both recruitment and selective dynamics. The phantom synthesizes latent half-specific tuning fields before producing counts. It preserves joint-space alignment, splits acquisition into halves and carries movement-independent side coding and action-specific side contrasts through time. These are engineered stressors, not measured human error rates.

The worker receives only observations over fixed-size binary pipes and calls Population.analyze in the supplied module. Both implemented hooks surround the upstream factor operator. The oracle estimates a nuisance subspace, uses a recruitment edge to align epochs, fits temporal modes to the resulting components, updates trial assignments with leave-one-out centroids and refines timing with out-of-half contrasts. It estimates pooled and half-specific factor amplitudes separately. Excess pooling sacrifices drift, whereas independent fits amplify noise and distort cross-half energy. The grader separately checks the exact upstream prefix and runs its factor decomposition again on every prediction and latent target. No output file or alternate entry point is consumed.

## Grading evidence

Each run has 12 regimes of 12 independent arrays. Losses are rooted after averaging. Caps apply to pooled errors and to every regime. Headroom below is 100 × (cap − error) / cap. Worst denotes the maximum across regimes for each axis. The limiting regime can differ by axis. Values are displayed rounded and checked at full precision.

|Gate|Axis|Cap|Dev|Margin|Stress|Margin|
|---|---|---:|---:|---:|---:|---:|
|Pooled|Attempt probability|0.197|0.166363|15.55%|0.150731|23.49%|
|Pooled|Latency (bins)|3.0|2.433841|18.87%|2.441299|18.62%|
|Pooled|Side|0.38|0.307257|19.14%|0.304743|19.80%|
|Pooled|Action|0.62|0.504310|18.66%|0.505822|18.42%|
|Pooled|Interaction|0.74|0.599168|19.03%|0.596310|19.42%|
|Pooled|Cross-half summary|0.222|0.178417|19.63%|0.173208|21.98%|
|Worst|Attempt probability|0.29|0.232006|20.00%|0.232158|19.95%|
|Worst|Latency (bins)|3.64|2.852886|21.62%|3.030043|16.76%|
|Worst|Side|0.62|0.499724|19.40%|0.484175|21.91%|
|Worst|Action|0.78|0.624982|19.87%|0.627271|19.58%|
|Worst|Interaction|0.96|0.771368|19.65%|0.788693|17.84%|
|Worst|Cross-half summary|0.28|0.227947|18.59%|0.221413|20.92%|

The discrete checks are mandatory in every session. Both suites passed all 144 sessions in both runs, including module integration, shapes, finite values, simplex, latency, centering and range checks. No fractional credit is available. Independent checks in audit.py confirmed a zero error for latent targets and agreement with a direct factor calculation to 1.12e-15 or better. They also checked geometry independently and rejected six invalid predictions.

## Controls

The untouched starter and the independently implemented decoder both reach the starter's unimplemented hook. The static control uses masked block centering, temporal smoothing, fixed alignment and cue averages. The strong control rejects bank artifacts, estimates fractional change times, removes low-rank background, iterates a leave-one-out discriminant with cue priors and shrinks marginal responses across halves. Both numerical controls return admissible outputs for the entire suite.

|Run|Reward|Attempt|Lag|Side|Action|Interaction|Summary|Regimes exceeding a cap|Regimes exceeding ≥2|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|nop|0.0|—|—|—|—|—|—|Interface failure|—|
|standalone_bypass|0.0|—|—|—|—|—|—|Interface failure|—|
|decoupled_or_static|0.0|0.712724|5.326628|0.592221|0.911289|1.171353|0.611922|12|12|
|strong_competent_baseline|0.0|0.180810|4.237409|0.393125|0.598340|0.679760|0.425293|12|11|
|oracle|1.0|0.166363|2.433841|0.307257|0.504310|0.599168|0.178417|0|0|

## Regime results

The two oracle columns show each regime's largest fraction of any applicable regime cap. Values at most one pass. The last column lists all regime caps broken by the strong control.

|ID|Primary stress|Dev|Stress|Strong control failures|
|---|---|---:|---:|---|
|0|Weak interactions|0.8035|0.8216|Latency (bins), Cross-half summary|
|1|Weak laterality|0.8060|0.7809|Latency (bins), Cross-half summary|
|2|Interaction dominant|0.8013|0.8042|Latency (bins), Cross-half summary|
|3|Half drift|0.6509|0.6342|Cross-half summary|
|4|High cue errors|0.7799|0.6648|Latency (bins), Cross-half summary|
|5|Broad latency|0.7838|0.7969|Latency (bins), Cross-half summary|
|6|Block drift|0.6756|0.6782|Latency (bins), Cross-half summary|
|7|Shared background|0.6487|0.6144|Latency (bins), Cross-half summary|
|8|Dropout|0.6526|0.6636|Latency (bins), Cross-half summary|
|9|Bank bursts|0.6788|0.6948|Latency (bins), Cross-half summary|
|10|Transient drive|0.6700|0.6917|Latency (bins), Cross-half summary|
|11|Combined fatigue and drift|0.8141|0.8324|Latency (bins), Cross-half summary|

## Reproduction and limits

Use check.sh build, controls.sh nop standalone_bypass strong_competent_baseline decoupled_or_static oracle oracle2, then check.sh oracle 871203 871203. The task test script runs the dev suite with root seed 193207. Seed sequences append regime and replicate indices. The independent stress seed was first evaluated after fixing the inference code and phantom. Both passed initially. Calibration tightened the pooled attempt cap and the worst attempt cap and adjusted the worst latency cap for the requested margins. No solver, seed or signal generation changes were made after seeing the stress results. This validates repeatability on two synthetic suites. It does not establish a pass rate for human recordings or a specific frontier model.

Final runs used the requested ARM64 image tag with 2 CPUs, two math threads, no network, a 3 GiB cgroup memory limit and no swap allowance. The measurements include signal generation, worker and grading. Peak memory is cgroup memory.peak, cumulative for the two stress runs in one container. Runtime is diagnostic only. Both runs of each suite produced exactly identical full-precision printed scores across all regimes.

|Suite|Seconds|Peak MiB|600 s / elapsed|Reward|
|---|---:|---:|---:|---:|
|Dev 1|37.756|178.3|15.9×|1.0|
|Dev 2|36.637|180.9|16.4×|1.0|
|Stress 1|41.730|177.2|14.4×|1.0|
|Stress 2|33.860|177.2|17.7×|1.0|

Evidence is in runs/final-*, runs/stress, runs/audit and runs/build. The final public manifest is in PUBLIC-HANDOFF.md. The tests are private verifier files, excluded from the image context. The handoff checker parsed task.toml through Harbor, compared the numeric contract against the verifier and scanned the whole task tree for provenance and machine identifiers.
