# Closed-loop section reconstruction

## Deliverable and isolation

Edit both `models/self_attention.py` and `models/model.py` in place. Each must differ from its starter. Implement the section encoder as `SelfAttention` and instantiate and use it in the coordinate denoiser `Model` for each section. Internal signatures and representations are yours. Preserve `model = Model(section)` and `model(frame)`. The evaluator checks that `models/__init__.py`, `models/sampling.py` and `models/engine.py` match their original bytes. It imports only these five files from the workspace. No other files, training runs, downloads, weights or entry points are used.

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

The fixed Section engine executes eight calls in descending order. Each frame is a read-only namespace. The map returned at each step t is Pₜ. The maps at 8 and 5 are committed to the instrument before another call. Counts for the next channel are drawn only after that commitment. Each exposure is made once. Previously released observations stay unchanged.

| t | frame.captures | Spatial output |
|---|---|---|
| 8 | empty list | reference, P₈ aims the first exposure |
| 7, 6, 5 | [broad] | first displaced map B, P₅ aims the second exposure |
| 4, 3, 2 | [broad, narrow] | recoil map C, read out at P₂ |
| 1 | [broad, narrow] | reference denoising return for the final transition |

`frame.t` is a Python integer. All tensors are CPU float64 except boolean `node_mask` (1,N), all true. `diffusion_time` is (1,1) with value t/8. `node_features` is x with leading batch dimension one. `positions` is (1,N,2), with exact anchors followed by the current query state. That noisy state can extend beyond the square. It is internal sampler state, with no direct observation of ground truth.

Every return must be a finite real numeric array convertible to NumPy float64 with shape (Q,2) in query order and both components in [−1,1]. No batch dimension or anchor rows. Tensors must be CPU without gradient tracking. The final map F must satisfy the same bounds. F is the state after the 1→0 transition, with no call at zero.

The supplied `Section.run`, `iterate_sampling` and `NoiseModel` define exact arithmetic including precision. Query initialization uses CPU float64 independent standard normal values from seed, subtracts the query centroid and adds the anchor centroid o. With Yₜ the current query state and s=t−1, the transition is

    Yₛ = o + a (Yₜ − o) + b (Pₜ − o)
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
| scan | 24 × 2 | noisy calibration of the two shear functions |
| slip, recoil | scalar each | shared displacement standard deviation σ and recoil multiplier k, same in both passes |

For each query draw an independent displacement Uᵢ with independent centered Gaussian components of standard deviation σ. A single U is shared across both passes. For j=1,2 let Hⱼ be a pair of consecutive shears with distinct unknown coefficients for each pass and axis. Define

    φ(v) = (1, sin(6v), cos(6v), sin(12v))
    x′ = x + φ(y) · θⱼ₁
    y′ = y + φ(x′) · θⱼ₂
    Hⱼ(x,y) = (x′, y′)
    B = H₁(R + U)
    C = H₂(R − k U).

H acts row-wise. Each smooth H has unit Jacobian determinant. U describes individual motion in addition to this smooth deformation. Each four-vector θ has independent components uniform on [−d,d] with a section drive magnitude d in [0.04,0.07]. For row l from 0 to 23 and axis a in {1,2}, scan[l,a−1] is φ(−0.6+1.2l/23) · θⱼₐ plus independent centered Gaussian noise of standard deviation 0.016. The second column measures the vertical shear as a function of its own input. No true coefficients or query displacements are provided.

In this simulated addressed exposure assay, define the illuminated fraction row-wise by

    f(Y,P,w)ᵢ = 0.15 + 0.85 exp(−‖Yᵢ − Pᵢ‖² / (2w²))
    A = f(R,P₈,w)
    L₁ = A
    L₂ = (1 − 0.45 A) f(B,P₅,0.8w).

Products between vectors are elementwise. The first pass irreversibly consumes 0.45 A of each label reservoir. A dimly illuminated query retains more label for pass two. The model cannot re-aim, undo depletion or request extra measurements.

Each query has an unobserved positive avidity Vᵢ shared across passes, with independent log Vᵢ distributed as a centered Gaussian of standard deviation 0.28. For each pass j use its own capture fields, mix matrix T and positions Y=B for broad or C for narrow. The pre-spill distinct-pair signal S, detected intensity λ and observed count law are

    eᵢ = efficiency[i] Vᵢ Lⱼᵢ
    Sᵢᵢ = 0
    Sᵢₕ = rate eᵢ eₕ exp(−‖Yᵢ − Yₕ‖² / (2 radius²))   for i ≠ h
    λ = ambient + T @ S @ Tᵀ
    count[i,h] ~ Binomial(n, 1 − exp(−λᵢₕ / n))           for i < h.

The two triangles store one observation per unordered pair. Off-diagonal zero and saturated counts are valid observations. Spill into the diagonal is discarded. The molecular warp applies only to the panel. Panel draws, read noise, displacement, shear coefficients, scan errors, avidity and the two streams of count randomness are mutually independent conditional on section geometry and calibration. Count draws within a pass are conditionally independent across unordered pairs given all latent variables, calibration and committed aims.

## Evaluation

The five section errors are lower-is-better. All norms are ordinary Euclidean norms. Let Dᵢ(Y) contain the eight closest other query indices to i in Y by squared distance, ties resolved by smaller query index. No anchor is a candidate.

1. Illumination loss is the mean over i of 1 − Aᵢ.
2. Broad tracking is the mean over i of ‖P₅ᵢ − Bᵢ‖.
3. Recoil tracking is the mean over i of ‖P₂ᵢ − Cᵢ‖.
4. Reference localization is the mean over i of ‖Fᵢ − Rᵢ‖.
5. Contact loss is 1 − (sum over i of |Dᵢ(F) ∩ Dᵢ(R)|) / (8Q).

Tracking and localization are in scanner units. The other two errors are dimensionless. Each of six regimes contains 40 independent sections. Compute the arithmetic mean within each regime, then the arithmetic mean of the six regime means for each pooled error. Every individual regime and the pool must independently meet all their ceilings. Compare float64 values with ≤, without rounding or additional tolerance.

| Error | Pooled ceiling | Each regime ceiling |
|---|---:|---:|
| Illumination loss | 0.187 | 0.197 |
| Broad tracking | 0.0138 | 0.0143 |
| Recoil tracking | 0.01145 | 0.01164 or 0.01258 |
| Reference localization | 0.0059 | 0.00608 |
| Contact loss | 0.0512 | 0.0528 |

For recoil tracking only, the regime ceiling is 0.01164 when √2 kσ ≤ 2w and 0.01258 when √2 kσ > 2w. Here √2 kσ is the root mean square radial displacement from recoil before shear and w is the first exposure width. This classification is constant within each regime. The pooled ceiling always applies to the original errors in scanner units.

Seven additional section executions check the interface and replay properties, outside these averages. On a repeated section separated by other runs, and separately after a one-to-one renaming of class and lane IDs, the maximum absolute component difference over all returns and F must be ≤1e−9. Reversing anchor and query order independently within their sets with corresponding permutations of the recorded observations and the same initialization seed must, after undoing the query permutation, change each of P₈, P₅, P₂ and F by at most 0.002 in mean Euclidean distance over queries. This replay uses the recorded counts, without resampling.

Resampling just the broad count randomness must preserve P₈ within 1e−9 and change P₅ by more than 1e−6. Resampling just the narrow count randomness must preserve P₈ through P₅ within 1e−9 and change P₂ by more than 1e−6. These comparisons use maximum absolute component differences. No capture is accessible before its release. Passing all requirements gives reward 1.0. Any failure gives 0.0.
