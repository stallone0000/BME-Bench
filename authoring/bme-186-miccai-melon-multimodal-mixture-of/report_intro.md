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
