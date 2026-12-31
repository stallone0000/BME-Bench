# Streaming twelve-lead reconstruction

Reconstruct clean, simultaneous electrical potentials under changing conduction, placement and perfusion. Transient repolarization changes belong in the output. Similar-looking disturbances at a moving electrode do not. The graded object is a single stream of twelve-lead waveforms. There are no event predictions or confidence outputs.

## Integration and causality

Complete `DenseHead.forward` in `network/model.py`. Keep the first 35 lines through the assignment of `wearable` byte-for-byte unchanged. Keep `network/__init__.py`, `network/backbone.py` and `network/receiver.npy` unchanged. You may append code and add Python modules under `network/`. The output must depend on the supplied tokens through the trained channel projection. Only the in-place head is called.

One recording is one subject. The runner creates a fresh `DenseHead()` for each recording, loads the supplied weight and bias with `strict=True`, then uses evaluation mode and `torch.no_grad()`. It calls the same instance once per completed beat in acquisition order. On each call the full current window and calibration are available. **Zero future beats are available.** The runner commits the returned array before sending the next window. It never returns labels or accepts revisions. Recording-specific state may persist only on that instance. No information may pass between recordings. Do not modify inputs, inspect tests or other processes, change the runner, use networking or write to stdout. The runner uses stdout for fixed-size binary results. Diagnostics may go to stderr.

Use CPU tensors. Return deterministic results. On fresh instances the first four beats of a recording must replay exactly. On that prefix the runner also tries two separate interventions with fresh instances, replacing all tokens by zeros or setting both readout weight and bias to zero. Each intervention must produce finite arrays with at least one sample different from the normal prefix. These probes receive the same IDs, masks and calibration. Only normal streams are scored for accuracy.

## Interface

`head(tokens, ids, lost, calibration)` returns a finite float32 or float64 tensor **[1,12,200]** in mV. The leading dimension is always one. Output channels are in ascending standard electrical identifier order, followed by increasing time on the original trigger clock. All indices start at zero, and [a,b) includes a and excludes b.

| Input | Type and shape | Meaning |
|---|---|---|
| tokens | float32 [1,3,8,48] | Frozen receiver features in channel, patch and feature order after the singleton batch axis |
| ids | int64 [3] | Two distinct nominal ECG identifiers and 12 in arbitrary order, fixed within the recording |
| lost | bool [1,3,8] | True for packet p replaced with zeros before encoding, covering [25p,25p+25) |
| calibration | float64 [2,9,13,200] | Clean paired subject measurements, indexed by pattern, effort setting, identifier and sample |

| Identifier | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Channel | I | II | III | aVR | aVL | aVF | V1 | V2 | V3 | V4 | V5 | V6 | PPG |

The trained projection `wearable` has shape [1,3,200] and type float32. It estimates the device signals in mV for ECG and dimensionless pulse units for PPG. It has residual error even for retained packets and can be nonzero at erasures. The raw query is unavailable. The calibration bypasses the receiver. Every sample j is at (j−70)×4 ms relative to the trigger. Successive 250 Hz windows are separate, nonoverlapping beats. No inter-window time series is supplied.

## Clean target and optical signal

These are synthetic measurement conventions. The score has no diagnostic interpretation.

The calibration contains two ventricular conduction patterns (0 narrow, 1 delayed) at efforts −1+k/4 for k in [0,9). The ECG is a cardiac dipole loop projected through fixed subject-specific limb and chest lead fields. Electrical axis, QRS structure, ST displacement, T morphology and pulse amplitude and delay vary with pattern and effort. The calibration PPG has a positive delayed pulse and reflection. Sample 70 denotes the main ventricular source reference, which need not coincide with an extremum of a particular lead.

For pattern p, channel c, effort z and calibration time v, define F(p,c,z,v) by linear interpolation in effort between adjacent settings and the following sample interpolation. Clip v to [0,199], set i=floor(v), f=v−i and let a,b,c₁,d be the values at i−1,i,i+1,i+2 with indices clipped to [0,199]. The value is

    b + f/2 × (c₁−a + f × (2a−5b+4c₁−d + f × (3(b−c₁)+d−a))).

The hidden effort eₙ lies in [−1,1]. It varies smoothly with superimposed beat jitter. Recovery lags exertion. Set h₀=e₀ and hₙ=0.8 hₙ₋₁ + 0.2 eₙ thereafter. Pattern pₙ can change abruptly on beats with electrical reception. It stays at the preceding pattern throughout total electrical loss.

Each beat has fractional trigger displacement D, relative QRS dilation S, T displacement Q and peripheral arrival offset P. Bounds in samples are |D|≤10, |Q|≤11, |P|≤5, with |S|≤0.22 dimensionless. All four evolve across beats. For u=j−D define v by piecewise linear interpolation between these knots, constant outside their range.

| u | 0 | 36 | 50−20S | 90+20S | 126+Q | 199+Q |
|---|---:|---:|---:|---:|---:|---:|
| v | 0 | 36 | 50 | 90 | 126 | 199 |

With b=clip((v−90)/12,0,1), the ordinary electrical component is B[c,j]=A F(pₙ,c,(1−b)eₙ+b hₙ,v) for c in [0,12). A is a common intrinsic ECG amplitude factor drawn uniformly from [0.96,1.04] per beat. The ordinary optical component is F(pₙ,12,eₙ,u−P).

### Transient physiology absent from calibration

Three spatial fields U, V, W are the 12 electrical values of calibration pattern 0, effort **index 4**, at samples 70, 144, 76 respectively. Each vector is divided by its own root mean square over the twelve leads. This normalization only defines the fields. The calibration does not contain labeled examples of the excursions below.

Define the unit-height Gaussian H(x,m,s)=exp(−0.5((x−m)/s)²) and smooth plateau L(x,l,r)=(1+tanh((x−l)/5))(1−tanh((x−r)/8))/4. Write J=L(v,91,128) and K=H(v,146,14). For signed beat loads a,d,w in mV, the simultaneous target in mV is

    Y[:,j] = B[:,j] + a U (J−0.75 K) + d V (J+0.75 K) + w W (J+0.4 K).

Every recording contains one run with nonzero a and another with nonzero d, in either order. These **active** runs last 6–10 beats each, 16 total. There is at least one **quiet** beat before, between and after the runs. The first duration and the positive partition of 16 quiet beats among the three gaps are sampled uniformly from their respective possibilities. Both orders are equiprobable. Both loads vanish on quiet beats. Each run has its own randomly signed peak scale of magnitude 0.095–0.165, multiplied by a beat factor in [0.82,1.18]. A run can start or stop during loss of electrical telemetry. Signs are equiprobable and the scale magnitudes and beat factors are uniform in their stated ranges. The background load w varies throughout, including quiet beats. These changes are separate from conduction pattern switches.

The reflected pulse varies with the episodes and with an independent vascular drift r. For x=u−P−τ the clean optical value in pulse units is

    F(pₙ,12,eₙ,u−P) + c₁ a H(x,137,10) + c₂ d H(x,155,10) + c₃ r H(x,146,10).

Here τ is a subject offset uniform in [−3,3] samples and the three subject response coefficients are independently uniform in [0.70,1.25] in the corresponding units. Neither vascular response nor drift is known. Background w and optical drift r follow the same stochastic law as the clock variables below, with (absolute bound, innovation SD) of (0.042,0.014) and (0.095,0.038) respectively. The pulse can be signed relative to its baseline.

Only Y is scored. The grader never shifts, scales, realigns, trims or imputes an output.

## Acquisition

Two changes of placement and device gain occur at unannounced beat boundaries. The first new placement starts at a uniformly sampled beat i from 7 through 14. The second starts at a uniformly sampled beat from max(i+5,17) through 26. The physical lead geometry of the target stays fixed. For the two nominal electrical identifiers in **ascending ID order**, the wearable pair before additive artifacts is

    G × diag(1+δ₁,1+δ₂) × [[cos θ,−sin θ],[sin θ,cos θ]] × [Y₁,Y₂]ᵀ.

Here Y₁,Y₂ denote the two selected target rows. The rotation models mixing of the two wearable axes. The shared acquisition gain G is constant within each placement, in [0.78,1.22]. The nominal angle is within ±0.84 radians with small beat jitter. Each electrical gain deviation δ is fixed per recording within ±0.032. Optical telemetry is the clean pulse multiplied by G times (1 + a recording bias within ±0.02 + small beat jitter). IDs refer to device channels even when the axes move. The input order may differ from the order in the formula.

With probability 0.32 per beat a randomly selected electrical device channel also receives a contact offset C L(j,l,l+q) **after** mixing and gain. Here C is uniform in [−0.26,0.26] mV, l in [83,107] and q in [24,54] samples. This disturbance is independent of physiological episodes and has no corresponding change in the target.

Independent baseline wander, broadband noise, mains pickup at 50 or 60 Hz and localized motion/contact transients are added before packet erasure. A retained packet may be contaminated. Each recording has four two-beat bursts with both ECG channels completely erased. The first beat has electrical reception. Consecutive bursts are separated by at least one reception beat. Outside these bursts at least one electrical channel retains patches 2 and 3 together. Optical patches 3 through 6 remain available even in a burst. Other packets can be lost. Reconnection and effort changes can coincide with gaps.

## Acquisition ranges by condition

The conditions describe the evaluation population. Calibration morphology is subject specific. The exact realized population and random seeds are private. Their labels, calibration parameters, random draws, switch times and latent states are unavailable to the head.

| Contact condition | Absolute nominal angle ceiling in radians | Maximum gain deviation | Broadband SD | Contact event probability | Initial packet loss probability |
|---|---:|---:|---:|---:|---:|
| Rotation | 0.84 | 0.22 | 0.022 | 0.22 | 0.075 |
| Motion | 0.63 | 0.16 | 0.030 | 0.53 | 0.080 |
| Loss | 0.74 | 0.18 | 0.025 | 0.36 | 0.155 |

Nominal angle and common gain are redrawn within these symmetric ranges at placement changes. Angle jitter has standard deviation 0.018 rad and optical gain jitter 0.01. Broadband noise is additive Gaussian in the respective device units. Wander is sinusoidal with amplitude 0.025–0.14 and angular rate 0.004–0.029 rad/sample. Mains amplitude is 0.65 times broadband SD. Contact events are per channel per beat, with Gaussian envelopes of width 1.5–10 samples, signed height up to 0.5 and local noise SD 0.11 inside the envelope. Optical wander and contact terms are multiplied by 0.38. Random packet loss is followed by the burst and reception rules above.

| Activity | Nominal effort cycles per recording | D innovation SD | S innovation SD | Q innovation SD |
|---|---:|---:|---:|---:|
| Gradual | 1.20 | 0.73 | 0.037 | 1.4 |
| Moderate | 1.65 | 0.88 | 0.046 | 1.7 |
| Brisk | 2.10 | 1.04 | 0.053 | 2.0 |

Effort follows a sinusoid of amplitude 0.86 with random phase, cycle count within 0.24 of nominal and additive Gaussian jitter of SD 0.075, clipped to [−1,1]. For each of D,S,Q,P,w,r the next value is 0.95 times its preceding value plus a centered Gaussian innovation, clipped to the stated bounds. P innovation SD is 1.25 samples. Each initial value lies within 78% of its absolute bound. Conduction can switch with probability 0.14 on each subsequent beat with electrical reception.

## Hard constraints and score

On all normal streamed beats every sample must be within [−4,4] mV. At every sample the absolute error in each limb identity must be ≤0.00001 mV using the returned I and II.

- III = II − I
- aVR = −(I + II)/2
- aVL = I − II/2
- aVF = II − I/2

For prediction X and target Y let E=X−Y. For a single lead on one beat let M(Z,a,b) denote the arithmetic mean of Z in [a,b), and R(Z) its maximum minus minimum in [40,106). Tied extrema have the same value. Write Z[j]=E[j]−M(E,4,14). Each quantity below is multiplied by 1000 to give µV.

| Axis | Error per beat and lead |
|---|---|
| Wave | mean of abs(E[j]) for j in [0,200) |
| Excursion | abs(R(X)−R(Y)) |
| ActiveST | abs(M(E,102,116)−M(E,4,14)) on the 16 active beats |
| QuietST | abs(M(E,102,116)−M(E,4,14)) on the 16 quiet beats |
| Late | mean of abs(Z[j]) for j in [124,180) |
| Outage | Wave restricted to beats with all 16 electrical packets lost |

Use all 12 leads, all 32 beats per recording unless restricted above (8 outage beats for Outage), with equal weight over leads and eligible beats. No abstention or exclusion mask is accepted.

The evaluation crosses four lead pairs, three contact conditions and three effort schedules with 32 independent subjects per combination, giving 1,152 recordings and 36,864 committed beats. Each recording belongs to one row of each factor. Each lead row averages its 288 subject scores equally. Each contact and each activity row averages its 384 subject scores equally. The pool is the unweighted mean of the four lead rows and counts each recording once. All comparisons use float64 without rounding. Every entry is an inclusive upper bound.

| Subset | Wave | Excursion | ActiveST | QuietST | Late | Outage |
|---|---:|---:|---:|---:|---:|---:|
| I + V2 | 18.28 | 35.57 | 43.70 | 24.75 | 21.93 | 29.45 |
| II + V2 | 16.77 | 35.19 | 38.93 | 22.12 | 19.29 | 28.23 |
| I + II | 18.15 | 36.66 | 41.85 | 25.87 | 21.45 | 29.35 |
| V2 + V5 | 17.08 | 36.02 | 39.49 | 22.93 | 19.92 | 27.84 |
| Rotation | 17.10 | 35.27 | 40.63 | 23.71 | 19.95 | 28.24 |
| Motion | 17.86 | 36.31 | 41.38 | 24.40 | 20.93 | 29.04 |
| Loss | 17.76 | 36.00 | 41.80 | 23.63 | 21.06 | 28.87 |
| Gradual | 17.04 | 35.67 | 41.16 | 24.45 | 20.07 | 27.05 |
| Moderate | 17.55 | 35.71 | 40.71 | 23.89 | 20.62 | 28.62 |
| Brisk | 18.12 | 36.20 | 40.75 | 24.05 | 21.25 | 30.49 |
| Pooled | 17.57 | 35.86 | 41.27 | 23.92 | 20.65 | 28.72 |

Verification uses two CPU cores and single-threaded numerical libraries. The full grading process has 1170 seconds inside the 1200 second verifier allowance. The sum of peak resident sizes of the grading process and its candidate worker must be ≤3072 MiB. The worker runs isolated Python with /workspace on its module search path. Only local dependencies and frozen parameters are needed.

Reward is 1 exactly when all 66 numerical limits, physical constraints, interface, integration and resource checks pass. Otherwise reward is 0. The zero-calibration call must also satisfy the output tensor interface. The single `python3 smoke.py` check uses a degenerate zero calibration, two electrical channels and PPG for shape and finiteness only. No reconstruction quality is assessed there.
