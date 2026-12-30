# Role A engineering report

**Scope.** T08_BSWS, neuro-signal, ARM64. The seed's training workload uses GPU. The packaged sensor and inference problem runs within the CPU exception, using the specified neuro-signal base with no installs, no GPU slot, no network and no proprietary data. The frozen instrument is an engineering surrogate. Its scores have no demonstrated clinical validity.

## Hot path and system design

Each regime supplies 172,800 paired triaxial samples spanning a duty-cycled 12 h shift. The clean phantom combines a rotated gravity vector, respiratory motion, moving cadence and harmonic content, posture changes and broadband movement. The synchronized bed witness carries chirping vibration, colored acceleration and shocks. Three lags and instantaneous signed quadratic terms mix through continuously drifting axis gains, in addition to white sensor noise, transient faults and missing packets. Removing all rapid components improves rest but destroys active detail. Over-aggressive interpolation and spike rejection perturb peaks and the log-power floor. Output scores depend on both views and on the entire shift.

The solver repairs the waveform and two aligned operators in `preprocess.py`, and wires them into `model.Monitor.forward`. Real upstream numerical code computes the 60/30 s statistics and 64/32 log spectra. The upstream pointwise gate, RMS normalization, sparse dispatch over four experts, shared gated expert, residual, additive multimodal attention and sigmoid heads run on CPU. See PROVENANCE for the extraction map and architectural simplifications. The parent independently reconstructs both views and repeats frozen inference on both recovered and clean data. The worker checks actual entry-point calls and return identities. Only fixed-size numeric arrays pass from the submission to the scoring parent. This is a correctness harness in a shared Harbor container, not a security sandbox.

The oracle initializes a coupled three-axis transfer by robust second-difference block regression, then refits with local movement-dependent observation precision. It removes packet losses and candidate transients from the precision, infers clean patches using smooth posture, harmonic and broadband covariance terms, and blends overlapping conditional estimates. The full model consumes both repaired views. There is no fitted clinical classifier, hidden-file lookup or stochastic optimization.

A private forward-hook trace (`check/trace.py`, output in `runs/trace`) on development regime 1 observed one invocation each of the gate embedding, shared expert, sparse dispatcher, spectrum encoder, attention and instrumented first classifier. Substituting clean statistics alone changed mean absolute output by 0.00084817. Substituting the clean spectrum alone changed it by 0.00081993. This checks that both branches affect inference. The public smoke passed the oracle.

## Regimes and protocol audit

|Index|Distinct stress combination|
|---:|---|
|0|Low-excursion motion near the drive tone|
|1|Near-coincident cadence and vibration with frequent activity|
|2|Slow sparse movement under strong nonlinear pickup|
|3|Fast movement, impulse load and a drive near half cadence|
|4|Large sustained movement and harmonic interference|
|5|Strong high-frequency vibration and gain drift|
|6|Slow coincident tones and strong nonlinear pickup|
|7|Small duty cycle with high read noise and packet loss|
|8|Rapid motion with a drive near its harmonic and strong gain changes|
|9|Large slow activity with clustered missing data|
|10|Weak intermittent movement with frequent transients and nonlinear coupling|
|11|Packet loss with simultaneous gain drift and harmonic overlap|

The contract pins time zero, gap and burst boundaries, local axis frames, pickup history, per-sample units, noncausal scope, overlap, virtual endpoints, final partial window, spectrum padding, DC and tie policy, scale factors, absolute tolerances, all hard bounds and both ceiling vectors. No quality feedback comes from the one public smoke input.

## Reproduction and controls

Use `./build`, then `./run oracle` twice and `./run oracle 'bash /check/stress.sh'` twice from this directory. The independent stress driver uses the same scorer and changes only the root seed from 820735 to 1159315671, regenerating the motion, witness, mixing, noise, impulses and losses for all regimes. That seed was unseen when the algorithm and shift-wide instrument were frozen. After its first pair of runs only the worst feature ceiling was tightened from 0.0305 to 0.0299, with no solver changes or relaxed limits. The final runs also seed the parent explicitly and diagnose short worker responses. The repeat pairs and negative controls were rerun on the final image. `./controls` runs the controls. Use fresh log files when timing repeats. The image tag is `bmebench-a-bme-186-miccai-melon-multimodal-mixture-of:dev`. The private runner enforces two CPU cores and all four two-thread settings, 3 GiB no-swap limit, disposable containers and disabled networking.

* `nop` leaves the two unfinished operators in place. `standalone_bypass` installs and exercises an independent lagged nonlinear least-squares waveform estimator without repairing the required modules. Both fail at the unchanged restoration method.
* `decoupled_or_static` uses a per-burst static 3×3 differential regression, interpolation and polynomial smoothing. It violates the waveform norm bound in regime 11 after eleven scored regimes.
* `strong_competent_baseline` uses the full nonlinear lag basis and continuous knots, seven vector Huber iterations on valid first differences, two local robust impulse passes, cubic interpolation and activity-adaptive polynomial smoothing. It supplies all required views and frozen predictions.
* `adaptive_spline` adds a second competitive numerical control with a redescending second-difference fit and an iteratively reweighted banded smoother with local third-difference penalty. It trades waveform detail for small downstream score error.

## Repeatability and cost

Wall is a conservative Docker invocation upper bound in seconds from fresh redirected log creation through last write, rounding out by one second. Judge time begins after parent imports. Peak is cgroup memory. CUDA is hidden and no GPU is requested. The 600 s timeout provides at least 11.1× the slowest invocation.

|Run|Reward|Judge s|Wall s ≤|Peak GiB|
|---|---:|---:|---:|---:|
|dev1|1.0|47.09|54|0.931|
|dev2|1.0|48.20|54|0.940|
|stress1|1.0|40.83|48|0.936|
|stress2|1.0|37.83|45|0.940|

The 72 individual values match exactly within each pair, as do all pooled and worst values. The structural gates are binary. Both runs on each suite passed frozen source integrity, required calls, float64 shapes and finiteness, waveform norm, restoration identity, both view tolerances and frozen score identity and tolerance. No slack percentage applies to an exact check.

## Quantitative gates

Headroom is 100 × (limit − error) / limit. Maximum refers to the largest of the twelve per-shift errors for that axis. Only displayed values are rounded.

|Gate|Limit|Dev|Room|Unseen|Room|
|---|---:|---:|---:|---:|---:|
|Mean Quiet|0.00168|0.0013656653|18.71%|0.001359287|19.09%|
|Mean Movement|0.00248|0.0020081356|19.03%|0.0019811065|20.12%|
|Mean Loss|0.0077|0.0063174124|17.96%|0.0061565627|20.04%|
|Mean Features|0.025|0.020431423|18.27%|0.01924629|23.01%|
|Mean Spectrum|1.86|1.5111449|18.76%|1.5056016|19.05%|
|Mean Scores|0.00216|0.0018034113|16.51%|0.0017724023|17.94%|
|Max Quiet|0.00189|0.0015219886|19.47%|0.0015317253|18.96%|
|Max Movement|0.00327|0.0026306182|19.55%|0.0025954732|20.63%|
|Max Loss|0.0117|0.0097749261|16.45%|0.0097503753|16.66%|
|Max Features|0.0299|0.024651878|17.55%|0.022901955|23.40%|
|Max Spectrum|1.97|1.5900201|19.29%|1.6441659|16.54%|
|Max Scores|0.00296|0.0023311144|21.25%|0.0023963986|19.04%|

## Negative controls

Each control used a fresh copy of the same image and the unmodified development verifier. Numeric columns below are equal-weight means. A dash denotes rejection before the full suite could be scored.

|Control|Reward|Quiet|Movement|Loss|Features|Spectrum|Scores|
|---|---:|---:|---:|---:|---:|---:|---:|
|nop|0.0|–|–|–|–|–|–|
|standalone_bypass|0.0|–|–|–|–|–|–|
|decoupled_or_static|0.0|–|–|–|–|–|–|
|strong_competent_baseline|0.0|0.0024503028|0.0029810322|0.010057936|0.03094699|2.1981643|0.003516452|
|adaptive_spline|0.0|0.0017118814|0.0028468406|0.0089196243|0.023737834|1.9122753|0.0016072586|

### strong_competent_baseline

Pooled failures include Quiet, Movement, Loss, Features, Spectrum, Scores. 9 regimes exceed two or more individual limits.

|Regime (zero based)|Individual limits exceeded|
|---|---|
|0|Quiet, Spectrum|
|1|Quiet, Movement, Loss, Features, Spectrum, Scores|
|2|None|
|3|Quiet, Movement, Loss, Features, Spectrum, Scores|
|4|Quiet, Loss, Features, Spectrum, Scores|
|5|None|
|6|Quiet, Features, Spectrum, Scores|
|7|Quiet, Features, Spectrum|
|8|Quiet, Movement, Loss, Features, Spectrum, Scores|
|9|None|
|10|Quiet, Spectrum|
|11|Quiet, Spectrum|

### adaptive_spline

Pooled failures include Quiet, Movement, Loss, Spectrum. 5 regimes exceed two or more individual limits.

|Regime (zero based)|Individual limits exceeded|
|---|---|
|0|None|
|1|Quiet, Movement, Loss, Features, Spectrum|
|2|None|
|3|Quiet, Movement, Loss, Features, Spectrum|
|4|Spectrum|
|5|None|
|6|Quiet|
|7|Quiet, Spectrum|
|8|Movement, Loss|
|9|None|
|10|Quiet, Spectrum|
|11|None|

Exact unrounded diagnostics and cgroup peaks are retained under `runs/`. The controls establish discrimination on these implementations. No blind frontier-model trial was performed.
