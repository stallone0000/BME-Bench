## Receiver calibration and drift

All indices start at zero. The following laws describe the phantom. Unless coupled explicitly, random choices are independent, real ranges are continuous uniform, integer ranges include both ends and random signs are equiprobable. All angles are radians and angular frequencies are radians/sample. Noise is additive. No waveform or Gaussian draw is clipped unless specified.

Receiver i belongs to bank j = floor(i/10). For each vibration b and bank j the settings are gain G, delay τ in samples and phase φ. All five banks switch at epoch 0. Each later epoch switches an independently drawn uniform unordered pair of distinct banks. The identities are unreported. Both vibrations on a switched bank receive new start settings. Unswitched settings equal the preceding epoch's **end** settings. No resetting, wrapping or clipping is applied to these carried values.

| Start settings on a switched bank | G | τ | φ |
|---|---|---|---|
| Reposition | [0.68,0.74] or [1.26,1.32] | ±[1.55,2.20] | ±[0.70,1.10] |
| Other families | [0.68,1.32] | [−2.20,2.20] | [−1.10,1.10] |

The two gain ranges in Reposition are equally likely. Draws are per vibration and bank. Drift has six coefficients per epoch shared by both vibrations. With x = (j−2)/2 and q = x²−0.5, each bank increment is D = D₁ x + D₂ q. Use a separate pair for each row.

| Increment | D₁, D₂ outside Reposition | D₁, D₂ in Reposition |
|---|---|---|
| Dτ | ±[0,0.55], ±[0,0.45] | ±[0.45,0.80], ±[0.35,0.60] |
| DG | ±[0,0.18], ±[0,0.14] | ±[0.14,0.22], ±[0.10,0.18] |
| Dφ | ±[0,0.38], ±[0,0.30] | ±[0.28,0.50], ±[0.20,0.38] |

At progress u the settings are `G = G_start exp(u DG)`, `τ = τ_start + u Dτ`, `φ = φ_start + u Dφ`. Both pilots use u = 0. Each driven or reflected packet uses **its own** fractional center c and `u = clip(c/N,0,1)` for the entire packet, including both interpolation terms. End settings use u = 1.

For either coefficient m, K = kernel[b,m,i,:] has taps 0…64 at lags −32…32. Append 63 zeros. Let F be its unnormalized 128-point real-input forward DFT with negative exponential and ωₖ = 2πk/128. Define

```
M[0]  = cos(φ)
M[k]  = exp(i (φ − ωₖ τ))     for 1 ≤ k ≤ 63, with i the imaginary unit
M[64] = cos(φ − π τ)
```

H[b,m,i,:] is G times the first 65 samples of the real inverse DFT of F M (Hermitian completion, factor 1/128). Set taps 0 and 64 to zero after transforming. H is zero outside the retained taps. There is no centering shift in the DFT.

Only switched banks receive pilots. Quiet samples 1248…1312 contain an added `1.2*(H[0,0]+H[1,0])` and samples 1448…1512 an added `1.2*(H[0,0]−H[1,0])`, so tap 32 lands at 1280 and 1480 respectively. Background and local interference can affect any receivers, including unswitched ones.

## Driven signal and mechanical memory

Each beat has an electrical anchor r, controls s and d, common coupling g in [0.85,1.22] and shared orientation p. At each epoch start p is in [−1,1] except in Reposition, where its magnitude is in [0.84,1] and its initial sign alternates between epochs from a random session sign. For each following beat p is the previous p plus an increment in [−0.29,0.29], clipped to [−1,1].

The first beat of the **session** has pre-beat states L = U = 0 and rate term ρ = 0. Otherwise Δ is the current R minus the previous R in samples on the concatenated driven clock. At a boundary Δ = N_previous − r_previous_last + r_current_first. Using the previous beat's post-beat states,

```
L = exp(−Δ/580) L_post
U = exp(−Δ/310) U_post
ρ = clip((160−Δ)/55, −1.5, 1.5)
```

The two centers, multipliers and simultaneous post-beat states are

```
A  = 0.56 s + 0.28 L + 0.11 U − 0.09 s L + 0.06 ρ
B  = 0.60 d + 0.24 U − 0.14 L + 0.08 d U − 0.11 ρ
c0 = r + 16 − 5.2 s + 2.4 d + 4.5 L − 3.2 U − 1.8 ρ + 1.2 s L
c1 = c0 + 55 + 12.5 B − 5.2 A + 1.8 A B
a0 = g (1 + 0.35 A + 0.06 A²)
a1 = 0.70 g (1 − 0.35 A + 0.05 B)
L_post = L + 0.44 s + 0.09 s U − 0.12 L³
U_post = U + 0.56 d − 0.10 s L − 0.14 U³
```

Each vibration b contributes `a_b (H[b,0] + p H[b,1])` centered at c_b. The session's reflection probability is drawn in [0.80,0.90] for Reflection and [0.20,0.35] otherwise. Independently per beat, with that probability **both** vibrations also return at c_b + δ with multiplier γ a_b and orientation p′. The pair shares one δ in [40,68], γ in [0.38,0.72] and p′ in [−1,1]. These draws are per reflecting beat. Reflections have no state update, further reflections or electrical trigger.

A packet at center c with j = floor(c) and f = c−j contributes at integer centers j and j+1 with weights 1−f and f, tap 32 at each center. Sum all contributions, including overlaps with later beats. Discard samples outside 0…N−1 without wrapping or carrying tails to the next epoch. The two post-beat states persist across all boundaries.

## Signal and disturbance distributions

Write `P(t;w,ω,ψ) = exp(−0.5 (t/w)²) cos(ω t + ψ)`. Packet carriers use ω in [0.43,0.86] and phase ψ in [0,2π]. Each unit mode has 50 independently drawn signed amplitudes ±[0.45,1.55] multiplying P at lags −32…32 with independent carrier, phase and width w in [5,9] per channel. Zero both endpoints and normalize jointly over taps and receivers to Euclidean norm one. K[b,0] combines an independent unit mode plus 0.55 times the same common unit mode for both vibrations, rescaled to norm h_b in [71,76] µm. K[b,1] equals a signed multiple of K[b,0] of magnitude in [0.33,0.52] plus an independent unit mode times 0.46 h_b. The first sign is random and the second opposite.

The following backgrounds are independent between recordings given the shared scales and loadings. Redraw the latter every epoch. Use t starting at zero separately in each recording.

* Independent white Gaussian noise with standard deviation in [0.38,2.59] µm per receiver, shared scale between radar and quiet.
* Four spatial modes with shared 50×4 independent standard normal loadings and two additional radar-only modes with independent 50×2 standard normal loadings. Each mode has its own standard Gaussian white series smoothed with a unit-sum discrete Gaussian at offsets −6…6, using half-sample symmetric reflection (−1 maps to 0, length maps to length−1). Its width σ and envelope bounds [a,b] are 1.5 and [0.55,5.2] µm for shared modes, 1.25 and [1.4,5.8] µm for radar-only modes. Multiply each smoothed series by `(l+h)/2 + (h−l)/2 sin(ν t+ψ)` before spatial mixing. Draw l in [a,a+0.45(b−a)], h in [max(l+0.35,a+0.25(b−a)),b], ν in [0.002,0.011] and ψ in [0,2π] per mode and recording.
* One cosine per recording with common frequency [0.005,0.014], common phase [0,2π] and independent zero-mean Gaussian receiver amplitudes with shared standard deviation [0.25,2] µm.

Local interference counts are drawn independently as follows. Each event selects receivers uniformly without replacement from all 50. Events may overlap. All Gaussian noise has mean zero.

| Interference level | Receivers per pilot window | Broadband bursts per driven epoch | In-band bursts per driven epoch |
|---|---:|---:|---:|
| Sparse | 0–3 | 1–2 | 1–3 |
| Dense | 6–9 | 4–6 | 5–8 |

* For each affected pilot receiver, add either independent white noise with standard deviation in [4,8] µm or a packet of signed amplitude ±[6,12] µm times P(t−c) with c in [18,46] and w in [6,10]. The two choices are equally likely. t = 0…64 within that window.
* Each broadband burst adds independent white noise over 41 consecutive samples on four receivers, with one standard deviation [3,6] µm per burst. Start uniformly at an integer from 0 to N−41.
* Each in-band burst covers six receivers at offsets −27…27 about an integer center from 27 to N−28. All six use P at those offsets with common w in [6,10] and common carrier frequency, independent phases and independent Gaussian amplitudes of shared standard deviation [5.5,10.5] µm per burst.

## Acquisition families

There are 40 sessions per family. Each includes 8 Fast sparse, 8 Fast dense, 12 Long sparse and 12 Long dense sessions. Within-epoch interval bounds [a,b] are [108,148] for Fast and [157,235] for Long. Set D = b−a. In each epoch the first anchor is uniform in [90,135], successive anchors use the 11 intervals, and N = floor(last anchor + a draw in [126,160]). Use zero-based beat k and interval index k for the gap from beat k to beat k+1. Clip intervals to [a,b] and true controls to [−0.96,0.96]. Below, each control has independent parameters and independent Gaussian jitter per beat. All parameters are redrawn per epoch except session signs and reflection probability. Trigonometric phases in this section are in [0,6.28].

* **Recovery** has interval `v + (w−v)(1−exp(−k/τ))/(1−exp(−10/τ))`, with v in [a,a+0.22D], w in [a+0.65D,b] and τ in [2.2,5.5]. Each control has an offset in [−0.22,0.22] plus a transient of random session sign and amplitude scaled by `0.78^epoch exp(−k/τ)`, with jitter SD 0.08. Initial amplitude ranges for s and d are [0.35,0.68] and [0.30,0.62].
* **Alternans** alternates short and long intervals starting with either equally often in probability. Fast uses [108,109.5] and [124,148], Long [158,159.5] and [186,235]. Each control has an offset in [−0.25,0.25], a slow term (0.14 sin(0.32 k + phase) for s or 0.14 cos(0.28 k + phase) for d), an alternating term of random session sign times (−1)^k with magnitude [0.38,0.62] for s or [0.28,0.54] for d, and jitter SD 0.06.
* **Reflection** and **Reposition** use intervals with offset in [a+0.18D,b−0.18D], sinusoidal swing of amplitude [0.08D,0.24D] and frequency [0.22,0.65], and independent Gaussian jitter SD 0.06D. Each control has an offset in [−0.30,0.30], sinusoidal variation with amplitude [0.20,0.48] and frequency [0.20,0.55], and jitter SD 0.16. Use sine for intervals and s, cosine for d, with independent phases. These families differ in their reflection, orientation and receiver laws above.

