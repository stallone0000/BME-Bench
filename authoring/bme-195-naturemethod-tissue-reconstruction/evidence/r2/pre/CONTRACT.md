# Closed-loop section reconstruction

## Deliverable and isolation

Edit both `models/self_attention.py` and `models/model.py` in place. Each must differ from its starter. Implement the section encoder as `SelfAttention` and instantiate and use it in the coordinate denoiser `Model` for each section. Both names must be classes. The evaluator checks for at least one encoder construction and one instance method call defined on SelfAttention beyond construction per section, and at least two distinct encoder output fingerprints across executions. Return section-dependent features from the encoder. Internal signatures and representations are yours. Preserve `model = Model(section)` and `model(frame)`. The evaluator checks that `models/__init__.py`, `models/sampling.py` and `models/engine.py` match their original bytes. It imports only these five files from the workspace. No other files, training runs, downloads, weights or entry points are used.

One CPU worker, Python isolated mode, one model instance per section. The import path includes a clean directory containing the five files. Keep all section state inside the instance. Use deterministic computations, fixed seeds for any randomness, at most two compute threads (including Torch intra-op) and no child processes. BLAS starts limited to one thread. Use only supplied arguments and installed libraries. Leave process I/O, files, engine, verifier, clocks, global settings and other sections alone. Do not inspect hidden state, derive latent draws from seeds or alter inputs. The verifier has a 570 s wall limit including imports, data generation and replays within a 600 s outer budget. Sum of peak resident sizes of grader and model worker must be ≤3072 MiB.

## Frame and panel

Indices start at zero. M mapped nuclei precede Q queries. N = M + Q, with M in 72–92, Q in 104–120 and G in 100–124. Smoke uses fewer rows and synthetic placeholders for shape checking only. A section is a subsample of a deformed two-dimensional tissue layout with variable density, orientation and nonuniform spatial tag loss. Each section is independent. Positions are row vectors (x,y) in normalized scanner units, x right and y up. All target positions lie in [−1,1]². There is no wrapping, grid rounding, clipping of targets or free alignment. Mapped coordinates always refer to the original material frame. Only queries participate in captures. All query-indexed fields use the same order throughout a run. Within-set order has no spatial meaning.

`section` is a dictionary of read-only NumPy arrays. Scalars have shape (). All reals are float64. All integers are int64.

| Field | Shape | Meaning |
|---|---|---|
| anchor | M × 2 | exact and immutable mapped positions |
| x | N × G | measured signed molecular residuals |
| kind, lane | N each | integer cell class and processing lane. Only equality within each field matters. Some labels can be missing among anchors |
| noise | N | independent molecular residual standard deviations |
| amp | 4 | standard deviations of two spatial terms, class and lane |
| scales | 2 | spatial lengths in corresponding order |
| warp | 2 × 2 | nonsingular molecular offset transform |
| mix | N × N | calibrated panel spill matrix |
| read | N | detector noise standard deviations |
| focus | scalar | first exposure width w |
| seed | scalar | integer seed for initial sampler noise |

All lengths, standard deviations, rates, efficiencies and background levels are positive. Every mix matrix in this task is nonnegative and doubly stochastic, with diagonal ≥0.64. Each index shares signal with at most one other index. Partners can differ between acquisitions.

Let R be the unknown Q × 2 reference map and Z the concatenation of anchor and R. Conditional on Z and calibration, each column of a latent panel X is an independent centered Gaussian with covariance

    h² = ‖(Zᵢ − Zⱼ) @ warp‖²
    Kᵢⱼ = sum over k=0,1 of amp[k]² exp(−h² / (2 scales[k]²))
           + amp[2]² [kind[i] = kind[j]] + amp[3]² [lane[i] = lane[j]]
           + noise[i]² [i = j].
    x = mix @ X + E

Brackets denote indicators. E has independent centered Gaussian entries of standard deviation read[i] on row i. No empirical centering or transform is applied.

## Calls and irrevocable exposures

The fixed Section engine executes eight calls in descending order. Each frame is a read-only namespace. The map returned at each step t is Pₜ. The maps at 8, 5 and 2 are committed to the instrument before another call. Counts and optical measurements for the next channel are drawn only after that commitment. Each exposure is made once. Previously released observations stay unchanged.

| t | frame.captures | Spatial output |
|---|---|---|
| 8 | empty list | reference, P₈ aims the first exposure |
| 7, 6, 5 | [broad] | first displaced map B, P₅ aims the second exposure |
| 4, 3, 2 | [broad, narrow] | recoil map C, P₂ aims the third exposure |
| 1 | [broad, narrow, recovery] | reference denoising return for the final transition |

`frame.t` is a Python integer. All tensors are CPU float64 except boolean `node_mask` (1,N), all true. `diffusion_time` is (1,1) with value t/8. `node_features` is x with leading batch dimension one. `positions` is (1,N,2), with exact anchors followed by the current query state. That noisy state can extend beyond the square. It is internal sampler state, with no direct observation of ground truth.

Every return must be a finite real numeric array convertible to NumPy float64 with shape (Q,2) in query order and both components in [−1,1]. No batch dimension or anchor rows. Tensors must be CPU without gradient tracking. The final map F must satisfy the same bounds. F is the state after the 1→0 transition, with no call at zero.

The supplied `Section.run`, `iterate_sampling` and `NoiseModel` define exact arithmetic including precision. Query initialization uses CPU float64 independent standard normal values from seed, subtracts the query centroid and adds the anchor centroid o. With Jₜ the current query state and s=t−1, the transition is

    Jₛ = o + a (Jₜ − o) + b (Pₜ − o)
    a = get_alpha_pos_ts(s,t) × get_sigma_pos_sq_ratio(s,t)
    b = get_positions_prefactor(s,t).

The same o applies at all steps, even across frame changes. There is no additional randomness or boundary clipping in this transition.

## Deformation and capture law

Each capture is a read-only dictionary with these arrays, in the same dtypes as the section.

| Field | Shape | Meaning |
|---|---|---|
| count | Q × Q | symmetric integer occupied-bin counts, diagonal placeholder zero |
| bins | scalar | integer bin capacity n per measured pair |
| efficiency | Q | calibrated endpoint sensitivity |
| rate, ambient, radius | scalar each | signal scale, background and proximity length |
| mix | Q × Q | endpoint barcode spill matrix for this pass |
| scan | 24 × 2 | noisy calibration of the two shear functions for this pass |
| slip, recoil | scalar each | σ and k, shared across passes |
| carry | scalar | retained fraction of previous pair signal before detector spill |
| axis | Q × 2 | unit directions of the addressed optical gratings |
| period | scalar | optical period in scanner units |
| fringe | Q × 2 | signed optical quadratures, cosine then sine |
| scatter | scalar | optical noise standard deviation |

### Motion

Each query has two hidden displacement vectors Uᵢ and Wᵢ. Before field-of-view selection, all components are independent centered Gaussians with respective standard deviations σ and 0.032. The first wash induces U. A second disturbance W accompanies recoil. Both persist into recovery. For j = 1,2,3 each smooth deformation Hⱼ acts row-wise by two successive shears

    φ(v) = (1, sin(6v), cos(6v), sin(12v))
    x′ = x + φ(y) · θⱼ₁
    y′ = y + φ(x′) · θⱼ₂
    Hⱼ(x,y) = (x′, y′)
    B = H₁(R + U)
    C = H₂(R − k U + W)
    D = H₃(R + 0.40 U − 1.25 W).

Each H has unit Jacobian determinant. The displacements are additional individual motions. Each four-vector θ has independent components uniform on [−d,d] with a common section drive d in [0.04,0.07]. The joint draw of U, W and all θ is conditioned on B, C and D having all components in [−0.94,0.94]. For row l from 0 to 23 and axis a in {1,2}, scan[l,a−1] for pass j is φ(−0.6+1.2l/23) · θⱼₐ plus independent centered Gaussian noise of standard deviation 0.004. The second column measures the vertical shear as a function of its own input.

### Addressing and reservoir

In this simulated assay, let Y₀ = R, Y₁ = B, Y₂ = C and Y₃ = D denote the material and displaced maps, distinct from the sampler state above. Addressing uses the map immediately before each wash. Readout uses the map immediately after it. For j = 1,2,3 in order, use the corresponding entries of

    aims = (P₈, P₅, P₂)
    widths = (w, 0.8w, 0.62w)
    depletion = (0.45, 0.48, 0.50)
    carry = (0, 0.24, 0.34).

Starting with a unit reservoir per query, all operations below act per query

    fⱼ = 0.15 + 0.85 exp(−‖Yⱼ₋₁ − aimsⱼ‖² / (2 widthsⱼ²))
    Lⱼ = reservoir_before × fⱼ
    reservoir_after = reservoir_before − depletionⱼ × Lⱼ.

A = f₁. Each pass consumes label irreversibly. A missed target retains more label but contributes less current signal. There are no retries or extra exposures.

### Proximity and optical channels

Each query has a positive avidity Vᵢ shared across passes, with independent log Vᵢ distributed as a centered Gaussian of standard deviation 0.28. At pass j use its capture fields, mix matrix T, capacity n and post-wash map Y = Yⱼ. Pair memory M₀ is a Q × Q zero matrix, independent of the number of anchors. It stores pre-spill intensities in physical query order. For distinct queries i,h,

    eᵢ = efficiency[i] Vᵢ Lⱼᵢ
    Sᵢᵢ = 0
    Sᵢₕ = rate eᵢ eₕ exp(−‖Yᵢ − Yₕ‖² / (2 radius²))
    Mⱼ = S + carryⱼ Mⱼ₋₁
    λ = ambient + T @ Mⱼ @ Tᵀ
    count[i,h] ~ Binomial(n, 1 − exp(−λᵢₕ / n))     for i < h.

The two triangles store one observation per unordered pair. Off-diagonal zeros and saturated counts are valid observations. Spill into the diagonal is discarded. The retained signal excludes ambient background, detector spill and counting noise.

A separate, unit-amplitude optical reporter measures a single periodic projection at each endpoint. It shares the same T and Y. Its response is independent of the proximity label reservoir and avidity.

    phaseᵢ = 2π (axis[i] · Yᵢ) / period
    Zᵢ = (cos(phaseᵢ), sin(phaseᵢ))
    fringe = T @ Z + E_opt.

E_opt has independent centered Gaussian entries of standard deviation scatter. The optical axes and periods are calibrated separately for each read. No cycle indices are supplied. The molecular warp applies only to the panel. Conditional on section geometry and calibration, the panel draws, read errors, joint motion draw, scan errors, avidity, optical errors and the three streams of count randomness are independent. Within a pass, counts are conditionally independent across unordered pairs given the latent variables, calibration, history and committed aims. Observations from recovery inform the final return. No separate estimate of D is submitted.

## Evaluation

The five section errors are lower-is-better. All norms are ordinary Euclidean norms. Let Dᵢ(Y) contain the eight closest other query indices to i in Y by squared distance, ties resolved by smaller query index. No anchor is a candidate.

1. Illumination loss is the mean over i of 1 − Aᵢ.
2. Broad tracking is the mean over i of ‖P₅ᵢ − Bᵢ‖.
3. Recoil tracking is the mean over i of ‖P₂ᵢ − Cᵢ‖.
4. Reference localization is the mean over i of ‖Fᵢ − Rᵢ‖.
5. Contact loss is 1 − (sum over i of |Dᵢ(F) ∩ Dᵢ(R)|) / (8Q).

Tracking and localization are in scanner units. The other two errors are dimensionless. Each of six regimes contains 40 independent sections. Compute the arithmetic mean within each regime, then the arithmetic mean of the six regime means for each pooled error. Every individual regime and the pool must independently meet all their ceilings. Compare float64 values with ≤, without rounding or additional tolerance.

| Acquisition program | Illumination loss | Broad tracking | Recoil tracking | Reference localization | Contact loss |
|---|---:|---:|---:|---:|---:|
| 1 | 0.1860 | 0.006291 | 0.005487 | 0.003655 | 0.03696 |
| 2 | 0.1913 | 0.007259 | 0.005505 | 0.003358 | 0.03526 |
| 3 | 0.1957 | 0.006931 | 0.006495 | 0.003849 | 0.03739 |
| 4 | 0.1865 | 0.007029 | 0.006624 | 0.003699 | 0.03651 |
| 5 | 0.1867 | 0.006380 | 0.004471 | 0.003038 | 0.03139 |
| 6 | 0.1917 | 0.006600 | 0.004678 | 0.003214 | 0.03434 |
| Pool | 0.1870 | 0.006663 | 0.005463 | 0.003411 | 0.03468 |

Program numbers identify fixed evaluation strata. Program identity and execution order are unavailable to the model. Every program uses the same interface and measurement laws.

Eight additional section executions check replay properties outside these averages. They consist of a base run, an intervening section, a repeat, a relabeling, a reversal and three count replays.

* For the repeat and separately for a one-to-one renaming of class and lane IDs, the maximum absolute component difference from the base run over all returns and F must be ≤1e−9.
* Reversing both anchor and query order within their sets with corresponding permutations of all recorded observations and the same initialization seed must, after undoing the query permutation, change each of P₈, P₅, P₂ and F by at most 0.002 in mean Euclidean distance over queries. This replay uses recorded counts without resampling.
* Each count replay changes only one pass's count randomness. Later passes retain their original random streams and use the new committed aims. All optical observations stay fixed. Compare maximum absolute component differences against the base run. Broad resampling must preserve P₈ within 1e−9 and change P₅ by more than 1e−6. Narrow resampling must preserve P₈ through P₅ within 1e−9 and change P₂ by more than 1e−6. Recovery resampling must preserve P₈ through P₂ within 1e−9 and change F by more than 1e−6.

Passing every requirement gives reward 1.0. Any failure gives 0.0.
