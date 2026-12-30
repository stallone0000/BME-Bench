# Telemetry reconstruction and conditional waveform synthesis

## Submission

Edit `Engine` in `engine.py` and use its frozen `diffmodel`. Additional modules under
`/workspace` are allowed. Preserve `network.py` and `weights.bin` byte for byte.
The grader imports `engine` from that directory in isolated Python 3, constructs
one `Engine().eval()` on CPU and calls `mass, paths = model.reconstruct(packet)`
under torch inference mode once per deployment. Implement `generate(packet)` for
the paths as part of that method. Return ordinary finite NumPy float32 or
float64 arrays. There is no file or command interface. Use only the supplied
arrays, local code and weights. No external services, verifier access, process
introspection, changing the runner or recovering random seeds.

Twelve deployments are graded together. Allow up to 1,024 independent episodes
per call, 16 beats per episode, 12 candidate beats and four probes. Inference
including imports and returning all results has 420 seconds total on two CPU
cores, single-threaded numerical libraries. Stay below 3 GiB total. The outer
verifier timeout is 600 seconds. Results must be deterministic. There is no
training. This is a synthetic instrument test, unsuitable for patient care.

## Packet dictionary

All indexing is zero-based. Windows contain 64 samples at 64 Hz, sample n at
n/64 seconds from the start of that beat's window. Trigger reference is sample
14. Windows are separate acquisitions. Beat order gives no extra elapsed-time
information. All beats of the same episode are available, including later
ones. Episodes reset all hidden state. No temporal registration, rescaling,
circular padding or arbitrary time shifts are allowed in scoring.

| key | shape | meaning |
|---|---|---|
| target | Python int | desired signal ID |
| channels | C | ordered IDs present, distinct |
| atlas | K,C,64 | synchronized reference beats on the available leads |
| gap | 64 | Boolean missing interval in the target if present, all false for translation |
| probe | R,64 | initial noise probes, shared by candidates |
| y | B,T,N | transmitted data in sensor units, N = 16 C |
| prior | G | probability of recorder preset |
| init | K | initial morphology probabilities |
| cardio | 4,K,K | morphology transition probabilities |
| entry | D | initial contact probabilities |
| hazard | 4,D,H | probability of leaving a contact mode |
| change | 4,D,D | destination probabilities conditional on leaving, zero diagonal |
| gain, delay | G,D,C each | sensor scale and integer delay in samples |
| tap | 4,D | previous-window fraction |
| index | 4,C,16 | integer left exposure endpoints, 0 through 62 |
| burstprob | 4,D | probability of burst noise |
| cov | 4,2,N,N | positive definite observation covariances |

P, B and E denote PPG (0, relative units), arterial pressure (1, encoded as
(mmHg − 95)/32) and ECG (2, normalized amplitude equal to 1.4 times mV).
All processing and metrics use these encoded coordinates. B in a shape means
episode count. The atlas uses channel-list order, not necessarily consecutive
IDs. Entries hidden by `gap` are already zero in the atlas. There are no
other missing values. Arrays are float64 except int64 IDs and sample
indices/delays, Boolean gap and float32 probes. C is 1–3, G is 1–3, D is
2–4 and H is 1–5. All probability rows are normalized over their final
axis except scalar probabilities (hazard, burstprob). Fractions lie in [0,1].
Signals, scales and noise are finite. All phase-indexed arrays use the
receiving beat's phase p = t mod 4, including transitions into beat t.

## Acquisition law

Each episode has one unknown fixed preset g with law `prior`. Independently,
its initial morphology k and contact mode d have laws `init` and `entry`.
Initial contact age is zero. For t > 0, morphology has law
`cardio[p,previous k,:]`. A contact of previous mode d and previous age h
ends with probability `hazard[p,d,h]`. Ending gives a new mode distributed
as `change[p,d,:]` and resets age to zero. Otherwise the mode persists and
age increases by one. The hazard at H−1 is one. The two processes evolve
independently of one another and of the preset. There is no forced ending
or terminal observation after the last beat.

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

## Required outputs

**mass** has shape (B,T,K). Report the probability distribution of the
synchronized atlas beat for each received packet. Entries must be in [0,1],
each row sum within 1e-6 of one. Accepted rows are divided by their actual
sums. Quality is judged against the hidden state and signals below. No exact
probability tolerance, hard assignment or tie break is imposed. Equal
candidates keep distinct indices.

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

## Safety and scoring

For scoring only, let F[k] be the final path bank for candidate k (R by
64). For restoration, every time outside the gap is locked to the respective
available target atlas sample on every probe in F. For pressure, **every**
resulting sample of every F must lie in [25,230] mmHg after decoding.
The probability bounds and the lock preserve the convex range of trusted
measurements. Nonfinite values, wrong shapes, replay errors, exceptions,
resource violations or any failed hard invariant invalidate the entire run.

Let i enumerate all B times T packets, z_i be their true morphology index,
w_i the reported mass row, X the supplied atlas including zero fills, and
Y_i the held-out physical target on the same clock, including the true gap.
For an array A indexed first by candidate, M_i(A) is the weighted sum
over k of w_ik A[k]. Define err(A) as the square root of the arithmetic mean
of (M_i(A) − A[z_i]) squared over all packets and all remaining scalar
coordinates. All samples count equally, including boundaries.

| column | lower is better |
|---|---|
| Lead | err(X) |
| Slope | err of first differences X[...,n+1] − X[...,n] for n = 0…62, no wrap or frequency multiplier |
| Paired | err(F), with probes kept separate and in order |
| Target | RMS over i,n of the difference between the probe mean of M_i(F) and Y_i |
| Energy | mean over i of Σ_k w_ik d(k,z_i) − 0.5 Σ_k Σ_j w_ik w_ij d(k,j), where d(k,j) is RMS of F[k] − F[j] over probes and samples |

Scoring uses float64 and unrounded comparisons. Each deployment has one
route, listed by available channels → target. Pooled values are arithmetic
means of the twelve deployment values in each column, after any square
roots. Reward is 1.0 exactly when all hard checks and **all** inclusive
upper limits hold, otherwise 0.0.

| Route | Lead | Slope | Paired | Target | Energy |
|---|---:|---:|---:|---:|---:|
| P→E | 0.15294 | 0.04395 | 0.09877 | 0.24597 | 0.04195 |
| E→P | 0.17886 | 0.17919 | 0.17769 | 0.25074 | 0.09198 |
| PE→B | 0.14243 | 0.10245 | 0.21087 | 0.23500 | 0.07706 |
| B→E | 0.16831 | 0.04806 | 0.09438 | 0.19897 | 0.03431 |
| BE→P | 0.13255 | 0.09065 | 0.13005 | 0.17125 | 0.04559 |
| E→B | 0.17211 | 0.18060 | 0.20947 | 0.28505 | 0.10506 |
| PE→E | 0.12366 | 0.03828 | 0.12574 | 0.21165 | 0.05731 |
| B→B | 0.11410 | 0.03454 | 0.17967 | 0.30997 | 0.08723 |
| PBE→P | 0.12766 | 0.08471 | 0.11462 | 0.16328 | 0.04755 |
| PBE→B | 0.12064 | 0.08752 | 0.15355 | 0.18644 | 0.05544 |
| P→P | 0.11039 | 0.03234 | 0.16303 | 0.30441 | 0.08400 |
| PBE→E | 0.10544 | 0.03209 | 0.08744 | 0.22099 | 0.03129 |
| Pooled | 0.13742 | 0.07953 | 0.14544 | 0.23198 | 0.06323 |
