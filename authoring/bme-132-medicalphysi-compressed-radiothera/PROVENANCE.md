# Private source record

Mojtaba Tefagh, Gourav Jhanwar, Masoud Zarepisheh. “Compressed radiotherapy treatment planning: A new paradigm for rapid and high‐quality treatment planning optimization.” Medical Physics. 2025 Jun, 52(6), 4642–4656. [PubMed record](https://pubmed.ncbi.nlm.nih.gov/40056137/). DOI 10.1002/mp.17736. Full text supplied as https://arxiv.org/pdf/2410.00756.pdf (preprint heading additionally includes “(CompressRTP)”). Read paper.txt pp. 1–25, checked the PDF layout on pp. 7 and 12. Sources are symlinks to the prefetched files.

Official repository https://github.com/portpy-project/compressrtp at 867ff1632026b9d25ae9ea84ca2a5612b2a076a9 (git rev-parse HEAD verified), Apache-2.0, no separate NOTICE. The initial repository path remains read-only.

| Paper | Exact upstream implementation | Benchmark connection |
|---|---|---|
| §2.1 Problem 1, Fig. 2, Appendix A | examples/matrix_spare_plus_low_rank.py:24–75 and compress_rtp/compress_rtp_optimization.py:41–74 | Physical rows are voxel samples and columns are beamlet intensities. Synthetic precomputed photon influence replaces the unavailable patient and commercial dose engine, retaining the black-box matrix setting. |
| §2.1 Algorithm 1, pp. 6–7 | compress_rtp/utils/get_sparse_plus_low_rank.py:10–29 | Strict greater-than primary selection and seeded truncated residual factorization. Code places singular values on the right, equivalent product to paper's left convention. Used as the initial split in engine/factors.py:8–19. |
| §2.2 Problem 2 and Table 1 | compress_rtp/compress_rtp_optimization.py:41–158 | Lifted Wx equality, target one-sided quadratic terms, organ quadratic and neighbor penalties, nonnegative fluence, maximum and volume-weighted mean limits. Adapted to local structures, open solvers and synthetic limits in engine/optimization.py:29–131. |
| §§2.3, 3.1, Table 2, Figs. 3–6 | examples/matrix_spare_plus_low_rank.py:76–122, compress_rtp/utils/get_sparse_only.py:6–24 | Compare compressed and full dose for the same intensity, under finite coefficient storage. Lung and prostate beam/fraction conventions motivate downscaled phantoms. Rank-zero comparator in the example is separate from the positive-rank path. |
| §§3.2–3.3, Figs. 7–12 | examples/matrix_spare_plus_low_rank.py:101–122 provides the two forward doses and structure evaluation only | Dose discrepancy and target versus organ quality motivate independent recalculation. The proprietary sequential planning, leaf sequencing and correction experiments have no full repository implementation and are not claimed here. |

This is a computational benchmark, not a reconstruction of patient data or evidence of clinical validity. Extra transfer and adjoint tests, error budgets and synthetic prescriptions belong to this task.

## Round 1 additions

The pinned checkout and the Apache license are unchanged. The parent still constructs the thresholded CSR support and residual singular factors through the adapted upstream split. It instantiates the original lifted objective and constraint branches, then assigns registered fluence and its auxiliary product for each independent dose evaluation. The static optimization model is a helper. Sweep feasibility, course safety and independent dense recomputation are checked outside it. The compressed model stays fixed while geometry, delivered intensity and accumulated exposure evolve.

The time-varying beam-plane registration, commissioned row sweep windows, causal feedback, complete-repair quadratic biological exposure, hot-volume integration and separate field delivery audit are new synthetic benchmark extensions. They are not claimed as upstream clinical functionality. The positive-increment row cost models an ideal single sweep. It omits explicit leaf mechanics, interdigitation and transmission. Transfer columns conserve registered intensity up to measured output gain at clamped boundaries. This is an idealized material-coordinate photon influence simulation without patient or treatment claims.

## Round 2 repair

The same two source adaptations remain on the grading path. The new field-angle-dependent off-axis boost in the reference exposure and the terminal pair of restricted sweep windows are synthetic commissioning choices. The grouped future planning approximation, preconditioned response fitting and post-conversion machine cap are benchmark solution code. The paper's evaluation compares dose distributions on lung and prostate cases. This benchmark instead evaluates a scaled synthetic operator, telemetry and course constraints. No clinical outcomes are inferred.

## Round 3 repair

Rechecked the linked checkout and paper sections against the two frozen prefixes. The current independent generator uses four nearby rays per field with a diffuse factored component and additive noise. This supersedes the earlier off-axis boost generator. Registration is bilinear within a field with edge clamping. The optimization prefix evaluates registered fluence and the low-dimensional auxiliary variable on every fraction. The adaptive planner's remaining-course quadratic program, commissioning weights and exposure constraints are benchmark extensions.

## Round 4 repair

Rechecked the seed, linked full text, checkout HEAD and both source mappings above. The verifier still uses the threshold and residual factorization and the lifted dose model on every course. The staged adaptive response fit and 8% future output reserve are benchmark solution choices. Neither is attributed to the paper.
