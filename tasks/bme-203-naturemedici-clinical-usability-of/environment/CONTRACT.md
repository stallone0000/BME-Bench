# Sequential matched review of an oncology decision aid

## Deliverable and limits

Complete the methods below the literal `    # PANEL EXTENSION` line in `/workspace/att_mil.py`. Preserve that line and every preceding byte. Preserve `MIL/model/torch_utils.py`. The verifier imports `MultiModal_Mixed_Attention_MIL` from that module. You may add local helper files, including compiled CPU code. Leave binaries ready for use. There is no build during verification.

Use only the supplied inputs, model and review context. Do not use the network, external records, verifier files, caller internals, model patches or persistent information between releases. No inspecting future data, modifying verification or changing model state, scores or input tensors. Computations must be deterministic, including repeat calls with equivalent inputs on fresh copies of the model. Use at most two CPU threads and keep the verifier process's peak RSS below 3 GiB. The outer verification budget is 600 seconds, including setup and reporting. The Python verification process has a 560 second wall limit including reference work.

This is a synthetic retrospective research simulation. Outcomes are for auditing only. There is no treatment recommendation.

## Release protocol

Each independent study has four releases of different patients. Within a release, two historical cuts of the same records are available before assignment. At the preview cut some optional tests are pending and survival follow-up may be shorter. At the final cut more tests and outcomes can be known. Patient order and matching are identical across cuts. Each release uses a fresh copy of the same frozen CPU model within a study. Weights vary between studies. The configuration is `n_feats=[11,128,768,4], n_out=4, z_dim=12, hidden_dim=24, temperature=0.7`, with other constructor defaults. The model is in double precision and evaluation mode. Calls run under `torch.inference_mode()`.

* `audit(self, x, mask, months, death, dcr)` returns a finite CPU torch.float64 tensor of shape (N,4,12). The verifier calls this separately for preview and final, in that order. Each audit is self-contained.
* Before allocation the verifier sets `self.review = (preview_scores, preview_mask, carry)`. The first two entries are your preview audit and its mask. The last is the CPU torch.float64 tensor of shape (2,4,12) defined below, initially all zero.
* `allocate(self, scores, mask, pairs)` receives your final audit, the final mask and the matched pairs. Return a CPU torch.int64 tensor of shape (P,) with entries 0 or 1. Entry b at index k assigns row pairs[k,b] to arm A and the other row to arm B. This decision applies at both cuts. The verifier commits the entire vector before the next release. No reassignment or future release information is available. Only carry passes between releases.

There are six hidden regimes, each with twelve studies. Each graded release has P = 256 pairs. Case mix, center, acquisition, turnaround and follow-up can shift within a study. Separate correctness probes include P = 16, individual audit calls, perturbed frozen weights, repeated inputs and reordered or reversed pairs. They may have identical cuts and zero carry. They require correct audits and valid balanced assignments without continuous quality limits. The smaller smoke fixture checks the interface only.

All indices are zero-based. N = 2P. All input tensors are read-only on CPU. Real inputs are finite float64, including 0/1 outcomes. Rows have no implied sorting.

* x is a list of four matrices of N rows. Columns of matrix 0 are binary sex, performance status (0–3), standardized log LDH, standardized log neutrophil-to-lymphocyte ratio, three smoking indicators (current, former, never), PD-L1 category (0,1,2), and brain, liver and bone metastasis indicators. Matrix 1 has 128 CT descriptors, matrix 2 has 768 slide features and matrix 3 has four alteration indicators (driver, KRAS, TP53, STK11). Use these dimensionless model inputs as supplied.
* mask is bool (N,4), true for recorded modalities. Column 0 is always true. Missing rows of the corresponding x matrix are zero. A recorded zero vector is still present.
* months, death, dcr have shape (N,). Time T is in months from immunotherapy initiation at zero to death (death=1) or last live contact (death=0), always positive. Disease control dcr is 1 for stable disease or partial or complete response, 0 for progression. These outcomes are for retrospective auditing only.
* pairs is int64 (P,2) and contains every row index exactly once. Each pair matches center, sex and dcr. Each distinct four-bit mask occurs an even number of times. Pair order and left/right order are arbitrary.

For each optional test the possible histories are absent at both cuts, present only at final, and present at both. Every joint history occurs an even number of times. Earlier recorded features and dcr are unchanged. Preview time is the minimum of final time and a positive administrative cutoff for that patient. Preview death is final death times the indicator that final time is at most the cutoff.

## Required audit quantities

Exercise the supplied model inside audit. Use its encode_all, masked attention, head and decode_all with their actual weights. Hooks check that every encoder, every mean projection, every decoder, attention and head execute. Use the deterministic mean vectors for both prediction and decoding. For any allowed subset of modalities the pooled vector is the input to the head in the supplied forward pass with that availability mask. Head outputs are three independent logits in disease control, 6-month survival, 24-month survival order, then log relative hazard h. Let F be the four outputs after applying a separate sigmoid to each of the first three, leaving h unchanged. Unless a subset is specified use the patient's recorded mask. Let z be the first three coordinates of the pooled vector.

Each following block has 12 columns. Concatenate in listed order with the innermost index varying fastest. All targets use the full cohort at the given cut of this release before assignment.

**0. Endpoint calibration.** For each of the three binary endpoints, the four entries are the signed probability residual (predicted minus observed) times (1,z). At landmark L, T ≥ L counts as survival even for a death at L. Death before L counts as 0. A live observation ending before L gives four zero entries for that landmark only.

**1. Survival score.** Four time bands in months are (0,6], (6,12], (12,24], (24,∞). For each distinct recorded death time t, let d(t) be the number of deaths at t. Risk weights p_i(t) are proportional to exp(h_i) over all rows with T_i ≥ t, zero elsewhere, summing to one. All tied deaths share the same risk set, including patients censored at t. Let m(t) be the risk-weighted mean of z at t. For patient i the three entries for a band are

    sum over death times t in the band of
    (d(t) p_i(t) − 1{death_i=1 and T_i=t}) (z_i − m(t)).

Count each distinct t once. There is no division by event count. A band without deaths contributes zeros. Censored patients can contribute while at risk.

**2. Cross-modal error.** Ordered source and target indices in ascending lexicographic order, omitting equal indices. For each pair the quantity is the sum of squared feature differences between the target decoder's output on the source mean and the supplied target vector, divided by the target width. If either is absent, use zero.

**3. Dependence on optional tests.** Three optional modalities in index order, each with four entries in F order. For a given optional modality its contribution is the expected change in F upon including it, averaged uniformly over all six orders of optional modalities. The before set consists of modality 0 and the optional indices preceding it in the order. The after set also contains that modality. Intersect both sets with the patient's recorded mask. Change means after minus before. An unavailable test has zero contribution.

Each audit element must be finite and satisfy absolute error ≤ 1e-8 + 1e-8 × abs(reference).

## Conservation and scoring

Both arms must have exactly the same count of patients in **every joint history** at every release. Encode each optional test j by the sum of its two presence bits. The history index is the sum of those digits times 3^(j−1) for j = 1,2,3. This gives 27 possible joint histories. The pair rule also balances center, sex and disease control. No particular valid orientation is prescribed. An invalid assignment fails verification and terminates that study immediately.

The grader uses independent reference audit tensors throughout scoring and state updates. There are two channels in this order.

1. The final audit.
2. The final audit minus the preview audit, element by element. This includes the effects of changed risk sets on all patients, even those with unchanged records.

For each channel, block and column separately, let D be the P-vector of left minus right values within pairs. B has P rows and 27 columns. Its row k is the one-hot vector for the left patient's history minus that for the right. Define E as the minimum squared Euclidean norm of D − Bv over real 27-vectors v. Use the minimum value even if v is nonunique.

Within each channel, for survival only, floor each E at 0.4 times the arithmetic mean of the four original E values for its same z coordinate across bands. Then floor all E values at 1e−16. Use these scales separately for each release.

Let L have shape (2,4,12) in channel, block, column order. Each entry is the corresponding sum over arm A minus the sum over arm B, divided by the square root of its floored E. Let C be the supplied carry. The next carry is C′ = C + L, with no rescaling, decay or reset until the next independent study. Each release counts toward quality immediately, including the first and last.

For each block j, compute the following release cost for each channel, and let Q_j be the **larger** of the two costs.

    mean over the 12 columns of (0.85 × C′² + 0.15 × L²)

This measures cumulative imbalance while also limiting imbalance among the new cases. Compute both of the following for every block.

* Pooled score is the arithmetic mean of Q_j over all 288 releases.
* For each regime form 48 values of (2 Q_j + sum of Q_k for k ≠ j) / 5, one per release. The safety score is the arithmetic mean of the largest 24 of these values. Select the largest half separately for each block within that regime.

All four pooled limits and all four safety limits in **each** regime must hold. Comparisons are inclusive without rounding.

The six regimes R1 through R6 have fixed safety ceilings to account for differences in case mix and data availability. The regime label is hidden. Each column applies to the indicated regimes separately.

| Block | Pooled maximum | Safety in R1, R2, R3, R5 | Safety in R4 | Safety in R6 |
| --- | ---: | ---: | ---: | ---: |
| Endpoint calibration | 0.0685 | 0.080 | 0.082 | 0.075 |
| Survival score | 0.0705 | 0.081 | 0.082 | 0.076 |
| Cross-modal error | 0.074 | 0.081 | 0.083 | 0.077 |
| Dependence on optional tests | 0.076 | 0.081 | 0.082 | 0.076 |

Reward is 1 if every requirement passes and 0 otherwise.
