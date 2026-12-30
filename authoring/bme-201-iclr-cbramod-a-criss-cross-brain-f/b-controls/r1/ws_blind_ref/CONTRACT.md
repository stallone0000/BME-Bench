# Causal differential EEG telemetry

## Submission and clock

Complete the class methods below the exact line `    # EXTENSION` in each of `stripes.py` and `instrument.py`. Keep each file through that line byte-for-byte unchanged, including its newline. Keep all of `bench.py` unchanged. These bytes define the instrument. Python helper files under /workspace and installed packages are allowed. Only the three method returns count. Keep the supplied forward operators, weights, frozen parameters, evaluation mode, inputs (including frame contents), harness, libraries and process settings intact. No test inspection, process interaction, file-based answers, network, external signals, cross-session learning or state sharing.

Each session has a fresh frozen model and five ordered triggers e = 0,…,4. Each trigger simultaneously supplies K parallel trial slots. Slot k at all triggers represents the same replay circuit. There is no time ordering between slots. The calling convention is `bench.acquire`. The harness sets `model.frame`, calls `bench.measure` and then `model.recover` with a copy of the returned response. State local to the model may persist for the session. Only the current and earlier inputs are available. The verifier copies and scores each return before releasing the next frame. Previous returns cannot be revised. All indices start at zero.

A session uses C = 14–18 electrodes, P = 4–5 seconds per trial, K = 768, G = 112–156 candidate events, H = 5–8 nuisance modes, S = 14–21 active events, and R = 4–7 faulty lines per trigger. There are M = 56–68 survey lines at trigger zero and 31–38 lines at subsequent triggers, with S + H + R < M. D = 3G + H. Sizes other than M are fixed within a session. The number of contact modes also changes after the survey. Separate calibration checks and the tiny public smoke use other sizes. The smoke checks only the schema.

## Calibration coordinates

One patch is 200 voltage samples at 200 Hz. Sample n of patch p is at p + n/200 seconds from that trigger. There are no partial patches, overlaps, gaps or guard samples. Lead order is fixed. Voltage fields and pilots use the common-average reference over the full montage. Do not remove, permute or re-reference surviving leads. A true mask entry replaces a whole patch by the fixed token even under perturbation. Retain the installed padding, normalization, spectral and boundary conventions. There is no temporal wrap.

All tensors are finite CPU PyTorch tensors. Calibration tensors are float32 except boolean masks and the float64 response. The model operates on voltage divided by 100 µV. Scalar products sum all aligned entries. The chart is the real derivative of the evaluation-mode forward, including the installed zero derivative of magnitude at a zero spectrum. Unmasked patches may be exactly zero.

* `pilot[1,C,P,200]` is the current background in µV. `mask[1,C,P]` marks unavailable patches. `readout[M,C,P,200]` contains linear weights supported on unavailable output patches. Line m is the scalar product of row m with the model output at batch 0. Pilots, masks and readouts may change on every trigger.
* `basis[D,C,P,200]` gives nominal additive fields in µV per coefficient including missing samples. The basis is fixed within a session. Each event g has three fields at 3g,…,3g+2 for Cartesian dipole components (right, anterior, superior) with a fixed waveform. Different sites can share waveforms. The last H fields represent ocular and muscle responses. Field normalization is included. There are no further time shifts.
* `TransformerEncoder.pullback(embedded, probes)` receives the masked pilot embedding `[1,C,P,200]` and encoder output covectors `[M,C,P,200]`. Return float32 `[M,C,P,200]`. Row m is the gradient with respect to the embedding at batch 0 of the scalar product of probe m with the encoder output at batch 0. The harness includes the final projection in the probes.
* `ArrayModel.transfer(pilot, mask, cotangent, basis)` receives embedding covectors of the same shape as the preceding return. Define T_e(b) for a single field b as the M derivatives at ε = 0 of the scalar products of these covectors with the patch embedding at (pilot + ε b)/100 with fixed mask. Return float64 `[M,D]`, column j equal to T_e(basis[j]). During acquisition this is the line sensitivity at the pilot in instrument units per coefficient. It is always the **nominal** transfer. Contact, stimulus and tail effects are excluded from this return.
* For each calibration return on each call, the Frobenius norm of the difference from an independently differentiated reference divided by the reference norm must be ≤ 0.00003. The reference uses float32 forward and voltage gradients, then float64 field contractions. The tolerance applies to the full response against the reference using the true cotangent. Both methods must also work independently without a frame, with arbitrary probes or cotangents and basis fields. A separate check uses C=12, P=3, M=24, D=30 with a zero unmasked patch. For a basis restricted to masked entries the true transfer is zero. The returned norm divided by the reference norm for the corresponding unrestricted basis must be ≤ 0.00003. Other reference norms are positive.

## Replay physics

`ArrayModel.recover(response, data, sigma, active, faults, groups)` receives your nominal transfer, measured lines `data[M,K]` in float64, a positive scalar noise scale σ in instrument units, and integers S, R, G. H = D − 3G. The named tuple `self.frame` is set on the array model before calibration and remains available through recovery. Its fields are as follows.

| Field | Value |
|---|---|
| index | integer e |
| stimulus | float64 [G] known relative response a_e, all ones at survey and in [0.64,1.18] thereafter |
| decay | scalar ρ_e, zero at survey and in [0.72,0.93] thereafter |
| tail | float32 [H,C,P,200] fixed relaxation fields in µV per state unit |
| modes | float64 [C,L_e] spatial contact modes Q_e with orthonormal zero-mean columns, empty at survey and 5–8 columns thereafter |
| covariance | float64 [M,M] positive definite relative line covariance Σ_e, identity at survey and condition number ≤ 241 throughout |

All physical equations after calibration use float64, with the reference voltage gradient promoted before any field contraction. Let B be the first 3G basis fields, O the final H, and TAIL the relaxation fields. For a field list and a coefficient matrix, juxtaposition denotes the sum of fields weighted by each column separately. There is no pilot contribution to the differential targets.

Each active g has an unknown fixed unit vector d_g in three dimensions and a fixed signed row w_g of K replay drives. The same S groups are active throughout. Their rows have full row rank but can be strongly correlated. All other blocks are exactly zero. The neural coefficients X_e have shape [3G,K]. The nuisance coefficients U_e have shape [H,K] and may vary freely at each trigger, including correlations with the replay. The relaxation state V_e has shape [H,K], with V_−1 = 0. The current nuisance drive loads the state after the measurement.

    X_e[3g : 3g+3] = a_e[g] d_g w_g       (active g)
    Z_e = B X_e + O U_e + TAIL V_(e−1)
    V_e = ρ_e V_(e−1) + U_e

Z_e is a bank of voltage fields. Contact loading affects the differential fields only. Let P_car subtract the mean over all C electrodes at each sample separately. The unknown mode amplitudes β_e are shared across slots at this trigger. The relative contact changes h_e = Q_e β_e have maximum absolute value ≤ 0.32, with h_0 = 0. They can jump between triggers. No transition law for β is imposed. Multiplication by h acts along the electrode axis.

    D_e(z) = z + P_car(h_e ⊙ z)
    data_e = T_e(D_e(Z_e)) + F_e + N_e

T_e acts separately on each slot with the true calibration. F_e is arbitrary additive corruption on exactly R whole readout rows, with support common to the K slots but free to change between triggers. These rows differ from missing voltage patches. Noise columns are independent centered Gaussian with covariance σ² Σ_e, independent between triggers. σ is constant within the session. All lines, including corrupt ones, carry noise.

Return the pair `(Xhat, Uhat)` of float64 tensors [3G,K] and [H,K] estimating X_e and U_e at this trigger in the supplied coordinates. There is no sign, rotation, scaling or permutation adjustment. Neither mode amplitudes nor past state estimates are requested.

## Hard checks at every trigger

1. The estimated nonzero blocks must match the true S active groups exactly. A block is nonzero if any entry is nonzero. Its second singular value must be ≤ 0.000001 times its first. Absolute neural and nuisance coefficients must be ≤ 25 and ≤ 40 respectively.
2. Every missing sample of B Xhat in every slot must have absolute value ≤ 100 µV. This is a phantom quality limit on the nominal neural field before contact loading, with no nuisance, tail or pilot.
3. Form the residual by subtracting T_e(D_e(B Xhat + O Uhat + TAIL V_(e−1))) from data_e, using true contact and true incoming state. Rank the original rows by descending Euclidean norm across slots, smaller index first for exact ties. The first R as a set must equal the true corrupt rows.

## Prefix noise scale and decision

For any current coefficient errors (Z,V) let W(Z) be B Z restricted to the current missing patches. All five readouts are nominal, before contact loading. Every norm includes all slots.

| Readout | Linear map L(Z,V) |
|---|---|
| Missing voltage | W(Z) |
| Fast changes | W(Z) at n+1 minus W(Z) at n within each patch for n=0,…,198, no padding or cross-boundary terms |
| Source components | Z |
| Nuisance separation | T_e(O V) on all M lines |
| Clean neural telemetry | T_e(B Z) on all M lines |

For each trigger use the prefix from 0 through e. The private normalization uses the true active groups, true healthy rows at each trigger and the differential of the replay equations at truth. Its coordinates are arbitrary variations δw_g, two orthonormal components of δd_g perpendicular to d_g, unrestricted δU_j and δβ_j for each j ≤ e. The same δd and δw apply at every trigger. Inactive groups do not vary. The tangent uses both terms of each product, including the effect of δβ_j on the full field Z_j. Variations of the state follow the same recursion with zero initial variation. The design, stimulus, decay and covariance are fixed.

J is the matrix of these variations mapped to noiseless measurements throughout the prefix, restricted at each j to the healthy rows I_j and left multiplied per slot by the inverse lower Cholesky factor of Σ_j[I_j,I_j]. Stack every resulting entry in consistent order. Let L' map the same coordinates to the selected readout of (δX_e, δU_e) at the current trigger only. J has full column rank and the denominators are positive. For each readout the dimensionless ratio is

    ||L(Xhat − X_e, Uhat − U_e)||_F / (σ ||L' J⁺||_F)

where ⁺ is the Moore–Penrose inverse. This is a local noise scale for the available observations, excluding future measurements.

Five regimes cover synchronous drives, contact dropout, ocular memory, crowded fast transients and correlated line interference. Each has two independent sessions. For each readout the arithmetic mean over all 50 equally weighted trigger ratios must be **≤ 1.22**. In each regime the maximum over its ten ratios must be **≤ 1.255** for that readout. All comparisons precede rounding.

Execution must be deterministic. One complete session is repeated on a fresh instrument. For each of the four tensors per trigger the Frobenius norm of the difference relative to the first return must be ≤ 0.000001. Run offline on two CPU cores with the harness's one Torch thread. Peak process RSS including verification must be ≤ 3072 MiB. The external verifier budget is 600 s with a 570 s guard on the grading process including generation, checks and replay. Every interface, integrity, accuracy, resource and hard check must pass for reward 1.0. Any failure yields 0.0.
