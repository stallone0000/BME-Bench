# Streaming cardiac telemetry and waveform synthesis

## Library and clock

Implement Engine in engine.py. Retain the supplied torch.nn.Module
interface and its CPU network.Backbone instance named diffmodel. Its
parameters and buffers must match weights.bin at entry and exit. The grader imports the library from /workspace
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
  and probe at each generate and start. Model execution is checked by forward hook
  (at least 6 K R batch items covering all six levels on each such call) and independent numerical replay.

Local modules are allowed. No training, external data or services, seed
recovery, verifier access, process introspection or runner modifications.
Use only local code, the supplied parameters and the library inputs.
Allow for twelve scored deployments of up to 1,024 episodes and 16 frames
each, plus up to six small calibration streams including repetitions.
The total inference budget including imports, startup and output transfer
is 420 seconds on two CPU cores with single-threaded numerical libraries.
Peak worker RSS must be at most 3072 MiB. The container has 4096 MiB. The verifier has a 600 second outer limit with a 550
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
charge levels. The radio buffer holds W=1…4 records. Arrays are float64
except int64 IDs, indices, delays, dump, service and symbols, Boolean gap
and float32 probes. Probability vectors and transition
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
| burstprob | 4,D | baseline burst probabilities |
| cov | 4,2,N,N | symmetric positive definite noise covariances |
| style | R | distribution of episode probe index |
| capacity | Python int | Q, charge units per pulse |
| alarm | Python int | W, radio buffer capacity in records |
| gates | 4,4,64 | signed target projection weights, charge units per encoded unit |
| sensitivity | 4,D | nonnegative event sensor sensitivity |
| link | 4,2,2,3 | symbol probabilities given phase, burst and status bit |
| dump | 4,D | recovery shunt limit in 0…Q−1 charge units |
| service | 4,G,D,2 | ordinary service in 0…4 records given phase, preset, contact and burst |
| pickup | 4,W+1,N | additive interference in sensor units given phase and incoming backlog |
| retry | 4,W+1 | extra burst probability given phase and incoming backlog |

The step inputs are y of shape (B,N) in sensor units and symbols of shape
(B,4) in status-line order. Symbol 0 or 1 reports a bit, possibly in error.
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
preset g and probe index r from init, entry, prior and style. Age h, residual
charge q, recovery latch a and radio backlog z all start at zero. The probe index is fixed for the episode.
At t>0, given the previous state, k has law cardio[p,old k,:]. Independently,
contact ends with probability hazard[p,old d,old h]. The hazard at H−1 is
one. On exit the new d has law change[p,old d,:], h becomes zero, and g has
law switch[p,new d,old g,:]. Without exit both d and g persist and h increases
by one. An exit or phase wrap preserves q, a, z and the old raw buffer.
Use the incoming z for the entire acquisition, including the burst draw.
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
position 16c+j. Add pickup[p,z,:] once after the aperture. This radio
interference never enters the raw buffer. Each beat has one Bernoulli
burst indicator u with probability of one

    1 − (1 − burstprob[p,d]) × (1 − retry[p,z]).

Add a zero-mean multivariate
normal vector with covariance `cov[p,u]`. These draws are independent across
beats and episodes conditional on the states. The covariance is in flattened
order, including within-lead and cross-lead correlations.

### Event link

A companion sensor encodes the canonical synthesized waveform F[k,r].
It has its own contact sensitivity. No delay, tap, gain or additive
sampled-link noise is applied to this waveform. At gate j=0…3 of the
current beat the integer input charge I is

    min(Q−1, floor(sensitivity[p,d] × |Σ_n gates[p,j,n] F[k,r,n]|)).

The calibration guarantees that perturbing every F sample by up to 3e−5
leaves I unchanged. The recovery shunt diverts some **incoming** charge
if the immediately preceding gate fired. The old residual is protected.
For each gate, with incoming latch a and charge q,

    diverted = a × min(I, dump[p,d])
    q + I = diverted + Q × bit + q_new
    0 ≤ q_new < Q,    bit ∈ {0,1},    a_new = bit.

Use the updated pair at the next gate, including gate 0 of the next beat.
There is no additional decay. The diverted charge is irrecoverable.

The status line for gate 3 misses the current transmission deadline.
The four status bits in packet order are the current gate 0, 1 and 2 bits
followed by the latch **entering gate 0** (zero initially). Conditional on
these bits and the same current u as on the sampled link, each symbol is
an independent draw from link[p,u,status bit,:], independent of the Gaussian
noise. This also applies to the late bit, even after a contact change.

### Diagnostic records and service

The separate diagnostic buffer receives one record for each **actual**
pulse on gates 0 through 3. The status link is independent of the buffer
given its bits and u. Neither erasures nor bit errors affect physical
state. For each beat let count be the sum of the four current emitted
bits. New records are eligible for immediate service before the capacity
limit applies. In the observed stream bonus is always zero.

    demand = z + count
    sent = min(demand, service[p,g,d,u] + bonus)
    z_new = min(W, demand − sent)
    lost = demand − sent − z_new

Only z_new carries over. Lost records cannot be retransmitted. Service
does not carry over. A loss means lost > 0. Merely filling the buffer
is allowed. Changes in backlog affect subsequent bursts and pickup.

### Hypothetical reserve

Immediately after each observed beat, consider the next ten beats with
one extra radio slot available for **one use**. At the first future beat
entering with z = W and drawing u = 0, use bonus = 1 and exhaust the
reserve, even if ordinary service would have sufficed. Every other future
beat uses bonus = 0. All other laws continue, including burst probability
and service evaluated at each new state. This hypothetical continuation
does not change the actual stream. Each forecast starts with a fresh
reserve regardless of any earlier predictions.

## Committed outputs

* mass has shape (B,K,R,Q). It represents the joint conditional law of
  current morphology k, episode probe r and final residual q, given the
  episode's received y and symbols through this frame inclusive. Keep
  equal-looking candidates distinct.
* risk has shape (B,6). Under the same information, columns 0…4 are the
  probabilities of **first loss** in the ten-beat hypothetical continuation.
  Column j covers delays 2j+1 and 2j+2 from t, inclusive. Column 5 means
  no loss in all ten beats. Exclude losses at t and earlier. The device
  law continues past the last received beat.
* Each output is a probability distribution per episode over all its
  non-batch axes. Entries must lie in [0,1], with sums within 1e−6 of one.
  Accepted rows are divided by their actual sums in float64.

Small calibration streams (B≤4, K≤3, R≤2, at most six frames) test the
probability definitions directly. Both normalized outputs must agree with
the conditional probabilities above to maximum absolute error 2e−5 at
every step. Repeated identical calibration streams must give identical
paths and normalized outputs. Equality checks on generate versus start,
reset, permutation of episodes and unchanged observation prefixes use
maximum absolute difference ≤1e−12. No returned array may be modified
by a later call. Scored deployments use the six empirical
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

L_i is the six-outcome reserve-policy first-loss law defined for risk, conditional
on the **true** current state (g,d,h,k,r,q,a,z) instead of received data.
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
| P→E | 0.121706 | 0.248479 | 0.037632 | 0.109162 | 1.245433 | 0.105562 |
| E→P | 0.118628 | 0.328391 | 0.052875 | 0.097789 | 1.278066 | 0.095005 |
| PE→B | 0.124398 | 0.467136 | 0.044952 | 0.051640 | 0.658368 | 0.092379 |
| B→E | 0.176927 | 0.255897 | 0.026563 | 0.100468 | 1.136924 | 0.107379 |
| BE→P | 0.152807 | 0.274116 | 0.031260 | 0.050666 | 0.571491 | 0.066278 |
| E→B | 0.109721 | 0.426396 | 0.089987 | 0.110664 | 1.542554 | 0.143377 |
| PE→E | 0.094682 | 0.307658 | 0.027608 | 0.080967 | 0.825115 | 0.092884 |
| B→B | 0.189838 | 0.481130 | 0.104463 | 0.132995 | 1.872323 | 0.118804 |
| PBE→P | 0.103050 | 0.231657 | 0.022213 | 0.054353 | 0.631945 | 0.101821 |
| PBE→B | 0.134623 | 0.323112 | 0.069850 | 0.102821 | 1.334193 | 0.090571 |
| P→P | 0.109812 | 0.353423 | 0.057349 | 0.134309 | 1.578952 | 0.124170 |
| PBE→E | 0.096468 | 0.268451 | 0.018002 | 0.060816 | 0.714443 | 0.100992 |
| Pooled | 0.125233 | 0.324047 | 0.047616 | 0.088789 | 1.094072 | 0.101256 |
