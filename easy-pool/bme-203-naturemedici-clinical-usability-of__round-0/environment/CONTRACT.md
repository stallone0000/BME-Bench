# Matched evaluation of an oncology decision aid

## Deliverable

Work in `/workspace`. Complete the methods below the literal `    # PANEL EXTENSION` line in `att_mil.py`. Preserve that line and the entire preceding byte sequence, and preserve `MIL/model/torch_utils.py`. The verifier imports `MultiModal_Mixed_Attention_MIL` from that module. You may add local helper files, including compiled CPU code. Leave any binaries ready for use. The verifier performs no build. Use only the supplied cohort and frozen model for each call. No network, external records, reading test files, modifying the evaluator, patching model components or exchanging information across cohorts. Use deterministic computations and fixed seeds. Keep total memory under 3 GiB and use at most two CPU threads. The entire verification has 600 seconds.

Each call concerns an independent retrospective cohort. The unit of assignment is a patient. This is a research simulation using synthetic baseline features and synthetic follow-up. No clinical recommendation is requested.

## Calling convention

The verifier supplies a fresh double precision CPU model in evaluation mode for each cohort. Configuration is `n_feats=[11,128,768,4], n_out=4, z_dim=12, hidden_dim=24, temperature=0.7`, with other constructor defaults. Frozen weights vary by cohort. Both methods run under `torch.inference_mode()` in one Python process, in this order.

* `audit(self, x, mask, months, death, dcr)` returns a CPU torch.float64 tensor of shape (N,4,12).
* `allocate(self, scores, mask, pairs)` receives that tensor as scores. Return a CPU torch.int64 tensor of shape (P,) with entries 0 or 1.

All indices are zero-based. N = 2P. The graded cohorts have P = 256. The smoke check is smaller. Inputs are CPU tensors, read-only. Real inputs are finite float64. Rows have the same order throughout, with no padding, time series or implied sorting.

* x is a list of four matrices of N rows. Columns of matrix 0 are binary sex, performance status (0–3), standardized log LDH, standardized log neutrophil-to-lymphocyte ratio, three smoking indicators (current, former, never), PD-L1 category (0,1,2), and brain, liver and bone metastasis indicators. Matrix 1 has 128 CT descriptors, matrix 2 has 768 slide features and matrix 3 has four alteration indicators (driver, KRAS, TP53, STK11). Use these dimensionless model inputs as supplied.
* mask is bool (N,4), true for recorded modalities. Column 0 is always true. Missing rows of the corresponding x matrix are zero. A recorded zero vector is still present.
* months, death, dcr have shape (N,). Time T is in months from immunotherapy initiation at zero to death (death=1) or last live contact (death=0), always positive. Disease control dcr is 1 for stable disease or partial or complete response, 0 for progression. These outcomes are for retrospective auditing only.
* pairs is int64 (P,2) and contains every row index exactly once. Each pair matches center, sex and dcr. Each distinct four-bit mask occurs an even number of times. Pair order and left/right order are arbitrary.

## Required audit quantities

Exercise the supplied model inside audit. Use its encode_all, masked attention, head and decode_all with their actual weights. Hooks check that every encoder, every decoder, attention and head execute. Use the deterministic mean vectors for both prediction and decoding. For any allowed subset of modalities the pooled vector is the input to the head in the supplied forward pass with that availability mask. Head outputs are three independent logits in disease control, 6-month survival, 24-month survival order, then log relative hazard h. Let F be the four outputs after applying a separate sigmoid to each of the first three, leaving h unchanged. Unless a subset is specified use the patient's recorded mask. Let z be the first three coordinates of the pooled vector.

Each following block has 12 columns. Concatenate in listed order with the innermost index varying fastest. All targets use the full cohort before assignment.

**0. Endpoint calibration.** For each of the three binary endpoints, the four entries are the signed probability residual (predicted minus observed) times (1,z). At landmark L, T ≥ L counts as survival even for a death at L. Death before L counts as 0. A live observation ending before L gives four zero entries for that landmark only.

**1. Survival score.** Four time bands in months are (0,6], (6,12], (12,24], (24,∞). For each distinct recorded death time t, let d(t) be the number of deaths at t. Risk weights p_i(t) are proportional to exp(h_i) over all rows with T_i ≥ t, zero elsewhere, summing to one. All tied deaths share the same risk set, including patients censored at t. Let m(t) be the risk-weighted mean of z at t. For patient i the three entries for a band are

    sum over death times t in the band of
    (d(t) p_i(t) − 1{death_i=1 and T_i=t}) (z_i − m(t)).

Count each distinct t once. There is no division by event count. A band without deaths contributes zeros. Censored patients can contribute while at risk.

**2. Cross-modal error.** Ordered source and target indices in ascending lexicographic order, omitting equal indices. For each pair the quantity is the mean squared feature error between the target decoder's output on the source mean and the supplied target vector. Divide by the target width. If either is absent, use zero.

**3. Dependence on optional tests.** Three optional modalities in index order, each with four entries in F order. For a given optional modality its contribution is the expected change in F upon including it, averaged uniformly over all six orders of optional modalities. The before set consists of modality 0 and the optional indices preceding it in the order. The after set also contains that modality. Intersect both sets with the patient's recorded mask. Change means after minus before. An unavailable test has zero contribution.

Each audit element must be finite and satisfy absolute error ≤ 1e-8 + 1e-8 × abs(reference).

## Assignment and balance

Entry b of the returned vector for pair k places row pairs[k,b] in arm A and the other in arm B. The disjoint arms must have identical counts for **every joint availability pattern**. The pair convention already gives equal center, sex and disease control strata. Any feasible assignment satisfying all quality bounds is accepted, including either orientation of a global arm swap.

For each audit column c, define a length-P vector D_c of left minus right values within pairs. Let B have P rows and eight columns, one per possible mask with modality 0 present, in increasing order of mask[1] + 2 mask[2] + 4 mask[3]. Each row is the left mask's one-hot indicator minus the right's. The scale E_c is the minimum over real eight-vectors v of the squared Euclidean norm of D_c − Bv. This accounts for the mandated exact mask balance. Use the minimum value even when the minimizer is nonunique.

For survival only, floor each E_c at 0.4 times the arithmetic mean of the four original E values for its same z coordinate across bands. This limits the weight of sparse follow-up. Then floor every scale at 1e-16. The imbalance for c is the square of the arm A sum minus the arm B sum (square the difference), divided by this final scale. The grader uses independent reference audit values for these calculations.

Every cohort score is the arithmetic mean of the 12 imbalances in its block. Each of 12 hidden populations has 16 independent cohorts. Populations vary case mix, follow-up, testing access and acquisition characteristics. Each population score is the arithmetic mean over its cohorts. The pooled score is the arithmetic mean over populations. Each population also has four safety scores. For block j the safety score is (3 times its population score plus the sum of the other three population scores) divided by 6. This gives equal weight to the focal block and the mean of the other three. It penalizes simultaneous imbalances in the same population even if no single block is extreme. No other population enters this calculation. All four pooled limits and all four safety limits in every population must hold simultaneously. Comparisons are inclusive with no rounding.

| Block | Pooled maximum | Safety maximum per population |
| --- | ---: | ---: |
| Endpoint calibration | 0.0145 | 0.0178 |
| Survival score | 0.01595 | 0.019 |
| Cross-modal error | 0.0152 | 0.0178 |
| Dependence on optional tests | 0.0144 | 0.017 |

Reward is 1 for meeting all requirements and 0 otherwise. The smoke fixture checks only types and shapes.
