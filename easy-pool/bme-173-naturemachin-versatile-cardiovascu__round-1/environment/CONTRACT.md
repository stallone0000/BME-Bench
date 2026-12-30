# Streaming cardiac telemetry and waveform synthesis

## Library and clock

Implement Engine in engine.py. The grader imports the library from /workspace
in isolated Python 3, constructs one Engine().eval() on CPU and uses torch
inference mode. Each deployment starts a new stream.

* `paths = model.start(packet)` clears all prior deployment state. Implement
  `model.generate(packet)` for this same path bank and use it in start.
  The calibration dictionary contains no observations.
* `mass, risk = model.step(y, symbols)` consumes exactly one synchronized
  frame for B independent episodes in unchanged row order. The first call
  is t=0. B is constant within a deployment. There is no end marker.
  Only frames 0 through t of that episode and its calibration are available
  for inference. Outputs are committed before the next frame is supplied.
  Earlier outputs cannot be revised. Never share evidence between episodes.
* Return ordinary finite NumPy float32 or float64 arrays. Results must be
  deterministic, including after reset. Treat inputs as read-only.
  Keep network.py and weights.bin byte-identical. Use the loaded frozen
  diffmodel in evaluation mode for all six transitions of every candidate
  and probe at each start. Model execution is checked by forward hook
  (at least 6 K R batch items per start) and independent numerical replay.

Local modules are allowed. No training, external data or services, seed
recovery, verifier access, process introspection or runner modifications.
Use only local code, the supplied parameters and the library inputs.
Allow for twelve scored deployments of up to 1,024 episodes and 16 frames
each, plus up to six small calibration streams including repetitions.
The total inference budget including imports, startup and output transfer
is 420 seconds on two CPU cores with single-threaded numerical libraries.
Stay below 3 GiB. The verifier has a 600 second outer limit with a 550
second internal watchdog. This synthetic instrument test is unsuitable
for patient care.

All indices start at zero. Each frame contains one beat window per episode,
64 samples at 64 Hz, sample n at n/64 seconds from window start, trigger
reference at sample 14. Windows are separate acquisitions. Beat ordering
gives no additional elapsed-time information. The receiving phase p = t mod 4
applies to every phase-dependent quantity, including transitions into t.
No alignment, rescaling or circular shifts in scoring.

## Calibration and frames

P, B and E denote PPG (0, relative units), arterial pressure (1, encoded as
(mmHg − 95)/32) and ECG (2, normalized amplitude equal to 1.4 times mV).
B in a shape is episode count. Processing and errors use encoded units.
C=1…3 distinct available channels, N=16 C, K=2…8 morphologies, R=1…3
probes, G=1…2 presets, D=2…3 contact modes, H=1…3 age bins and Q=2…7
charge levels. Arrays are float64 except int64 IDs, indices, delays and
symbols, Boolean gap and float32 probes. Probability vectors and transition
rows sum to one over the last dimension. All probabilities and fractions
are in [0,1]. Inputs are finite. No missing values other than those defined
here. The packet dictionary has the following fields.

| key | shape | meaning |
|---|---|---|
| target | Python int | desired signal ID |
| channels | C | available IDs in atlas order |
| atlas | K,C,64 | calibrated condition beats X in channel-list order |
| gap | 64 | missing target samples, already zero in X, all false if target unavailable |
| probe | R,64 | initial noise probes shared by candidates |
| init | K | initial morphology law |
| cardio | 4,K,K | morphology transition |
| entry | D | initial contact law |
| hazard | 4,D,H | scalar exit probabilities |
| change | 4,D,D | contact destination given exit, zero diagonal |
| prior | G | initial preset law |
| switch | 4,D,G,G | preset transition at contact change, indexed by new contact |
| gain, delay | G,D,C each | channel scale and integer sample delay |
| tap | 4,D | previous raw window fraction |
| index | 4,C,16 | integer left exposure endpoints in 0…62 |
| burstprob | 4,D | scalar burst probabilities |
| cov | 4,2,N,N | symmetric positive definite noise covariances |
| style | R | distribution of episode probe index |
| capacity | Python int | Q, charge units per pulse |
| alarm | Python int | high traffic threshold, 1…4 pulses per frame |
| gates | 4,4,64 | signed target projection weights, charge units per encoded unit |
| sensitivity | 4,D | nonnegative event sensor sensitivity |
| link | 4,2,2,3 | reported symbol probabilities given phase, burst and emitted bit |

The step inputs are y of shape (B,N) in sensor units and symbols of shape
(B,4) in gate order. Symbol 0 or 1 reports a pulse bit, possibly in error.
Symbol 2 reports erasure. The four gates are internal to one frame.

## Frozen waveform bank
**paths** has shape (K,R,7,64). It represents the calibrated target for every
candidate and probe, independent of which candidate was actually transmitted.
All seven states must agree with a separate CPU replay to maximum absolute
error 3e-5. The following defines the network interface and consistency
conditions for that replay.

* State indices 0 through 6 correspond to noise levels 48, 40, 32, 24,
  16, 8, 0 in the supplied schedule. Index 0 equals the corresponding
  probe. Index 6 is still at level 0. There is no extra prediction there.
* The network takes float32 windows of shape (batch,1,256), four contiguous
  64-sample slots in P,B,E,auxiliary order. Available slots contain the
  candidate's atlas channels. Only in this model input, replace target gap
  samples by −2.5. The evolving state occupies slot `target` for translation
  or slot 3 for restoration (target in channels). Unused slots are zero.
* In `diffmodel(x, diffusion_step, mask, mode, borrow_mode)`, diffusion_step
  is the current level as a torch long vector (one per batch item or one
  shared value). Mode is the evolving slot, borrow_mode the physical target
  ID. The shared 256×256 attention mask has queries on rows and keys on
  columns. A query can read its own slot and all available condition slots,
  at all times. All other pairs are blocked. Use the network's evaluation
  behavior, including its native convolution padding and positional clock.
* The output (batch,1,64) estimates the clean signal in encoded units.
  At any level s, a state with clean component m and standardized noise e
  has signal coefficient sqrt(alpha[s]) and noise coefficient
  sqrt(1−alpha[s]), where alpha is the cumulative array on Engine.
  For each adjacent pair of states both must admit **the same** e and
  **the same** m, with m equal to the network prediction at the earlier
  path index. Each pair has its own components. No fresh noise, clipping,
  gap overwrite or probe averaging inside the path.

Let F[k,r] be the 64 samples at path index 6 from the reference replay.
If target is available (restoration), replace every sample outside the gap
by the corresponding target sample from X[k] for every r. For translation
there is no replacement. This lock applies to F only, never to returned
paths. For pressure, **every** sample of the similarly locked submitted
bank must decode into [25,230] mmHg, inclusive.

## Device law

Each episode begins with independent draws of morphology k, contact d,
preset g and probe index r from init, entry, prior and style. Age h and
residual charge q start at zero. The probe index is fixed for the episode.
At t>0, given the previous state, k has law cardio[p,old k,:]. Independently,
contact ends with probability hazard[p,old d,old h]. The hazard at H−1 is
one. On exit the new d has law change[p,old d,:], h becomes zero, and g has
law switch[p,new d,old g,:]. Without exit both d and g persist and h increases
by one. Neither an exit nor a phase wrap resets the charge or old buffer.
There is no forced terminal event. All draws are conditionally independent
except for the dependencies specified here.

### Sampled link

The raw buffer of a beat in state (g,d,k) is the corresponding atlas row,
each channel c delayed by `delay[g,d,c]` and multiplied by `gain[g,d,c]`.
Positive delay moves features later. Raw sample n reads atlas sample
n minus delay, with zero outside [0,63]. Channels use their own gain and
delay. At t = 0 the device exposes just the raw buffer. At subsequent beats
it exposes a blend with fraction `tap[p,current d]` of the immediately
previous **raw** buffer and the complementary fraction of the current raw
buffer. The old buffer retains its original contact, morphology and timing.
Prior averaging and observation noise are never fed back.

For each channel c and packet sample j the noiseless transmission is the
arithmetic mean of exposed samples at `index[p,c,j]` and one sample later.
This same aperture applies to both buffers. Flatten in channel-major order,
position 16c+j. Each beat has a fresh Bernoulli burst indicator u with
probability `burstprob[p,current d]` of one. Add a zero-mean multivariate
normal vector with covariance `cov[p,u]`. These draws are independent across
beats and episodes conditional on the states. The covariance is in flattened
order, including within-lead and cross-lead correlations.

### Event link

A companion sensor encodes the canonical synthesized waveform F[k,r].
It has its own contact sensitivity. No delay, tap, gain or additive
sampled-link noise is applied to this waveform. At gate j=0…3 of the
current beat the integer charge deposit is

    min(Q−1, floor(sensitivity[p,d] × |Σ_n gates[p,j,n] F[k,r,n]|)).

Devices are calibrated so the deposit is unchanged by perturbing each
F sample by at most 3e−5. The gate obeys exact charge conservation

    q_in + deposit = Q × bit + q_out,    0 ≤ q_out < Q,    bit ∈ {0,1}.

The first gate receives the previous frame's final residual (zero initially).
Each other gate receives the preceding gate's residual. The residual after
gate 3 is the frame's q. Given the emitted bits and **the same** burst u as
on the sampled link, reports are independent draws from link[p,u,bit,:],
independent of the Gaussian noise. Errors and erasures never change the
physical charge or emitted count. A high traffic frame has at least alarm
emitted pulses, irrespective of reports.

## Committed outputs

* mass has shape (B,K,R,Q). It represents the joint conditional law of
  current morphology k, episode probe r and final residual q, given the
  episode's received y and symbols through this frame inclusive. Keep
  equal-looking candidates distinct.
* risk has shape (B,6). Under the same information, columns 0…4 are the
  probabilities that the **first** high traffic frame among the next five
  is respectively t+1 through t+5. Column 5 means none. The current frame
  is excluded. The device law continues past the last received beat.
* Each output is a probability distribution per episode over all its
  non-batch axes. Entries must lie in [0,1], with sums within 1e−6 of one.
  Accepted rows are divided by their actual sums in float64.

Small calibration streams (B≤4, K≤3, R≤2, at most six frames) test the
probability definitions directly. Both normalized outputs must agree with
the conditional probabilities above to maximum absolute error 2e−5 at
every step. Repeated identical calibration streams must give identical
paths and normalized outputs. Scored deployments use the six empirical
limits below. No additional probability tolerance applies there.

## Deployment losses

Write i for an episode-frame pair, (k_i,r_i,q_i) for the true triple,
w_i for its submitted distribution over triples, m_i for the marginal
over pairs (k,r), and v_i for the marginal over k. Y[k] is the held-out
clean target of the synchronized phantom beat, including the true gap.
It is used only in Target. The event encoder uses F, which need not equal Y.
Define M_i(A) as the expectation of A under w_i using the appropriate
marginal. Distance d(a,b) for candidate-probe pairs a,b is the RMS
difference between F[a] and F[b] over the 64 samples. Let a_i=(k_i,r_i).

| Axis | Lower is better |
|---|---|
| Lead | RMS of M_i(X) − X[k_i] over i, channels and samples, including zero fills |
| Target | RMS of M_i(F) − Y[k_i] over i and samples |
| Energy | Mean over i of Σ_a m_i(a) d(a,a_i) − 0.5 Σ_a Σ_b m_i(a) m_i(b) d(a,b) |
| Charge | Mean over i and j=0…Q−2 of (Σ_{k,r,q≤j} w_i(k,r,q) − 1{q_i≤j})² |
| Joint | Mean over i of −ln(max(1e−12,w_i(k_i,r_i,q_i))) |
| Forecast | Square root of the mean over i of Σ_{j=0…5} (risk_i[j] − L_i[j])² |

L_i is the six-outcome first-high-traffic law defined for risk, conditional
on the **true** current state (g,d,h,k,r,q) instead of received data.
It averages over all future state changes. No particular realized future
is used as the forecast label.

All means are arithmetic with equal weights. Pooled scores average the
twelve route values in each column after any square roots. Comparisons
use unrounded float64 values. Reward is 1.0 exactly when all hard checks,
resource limits and every inclusive ceiling hold, otherwise 0.0. Invalid
outputs, exceptions, bypass or tampering fail the run. Routes list available
channels followed by the target.

| Route | Lead | Target | Energy | Charge | Joint | Forecast |
|---|---:|---:|---:|---:|---:|---:|
| P→E | 0.131887 | 0.236955 | 0.066962 | 0.155659 | 3.363243 | 0.164510 |
| E→P | 0.187819 | 0.217484 | 0.069755 | 0.110544 | 2.832370 | 0.306431 |
| PE→B | 0.174102 | 0.203802 | 0.080773 | 0.091406 | 1.919563 | 0.242315 |
| B→E | 0.242652 | 0.280096 | 0.053891 | 0.101903 | 2.249333 | 0.165321 |
| BE→P | 0.156513 | 0.167401 | 0.051675 | 0.072541 | 1.587649 | 0.232375 |
| E→B | 0.191448 | 0.325489 | 0.130060 | 0.097916 | 2.027390 | 0.305545 |
| PE→E | 0.120903 | 0.251453 | 0.050594 | 0.139198 | 3.311540 | 0.127064 |
| B→B | 0.139714 | 0.293679 | 0.098607 | 0.084484 | 2.515887 | 0.284207 |
| PBE→P | 0.132608 | 0.200222 | 0.066367 | 0.094935 | 2.175556 | 0.240318 |
| PBE→B | 0.157975 | 0.248709 | 0.094740 | 0.077982 | 2.112755 | 0.213797 |
| P→P | 0.104680 | 0.321659 | 0.081906 | 0.104210 | 2.497356 | 0.284700 |
| PBE→E | 0.138872 | 0.231947 | 0.038819 | 0.093236 | 1.798090 | 0.100816 |
| Pooled | 0.153266 | 0.242960 | 0.072111 | 0.099831 | 2.315556 | 0.217554 |
