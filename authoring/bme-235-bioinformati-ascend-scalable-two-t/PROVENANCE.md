# Grounding record (private)

Stephen Asiedu and David Watson. “ASCEND: scalable two-tier causal discovery on high dimensional multi-omics data.” Bioinformatics (2026), DOI 10.1093/bioinformatics/btag863 (seed metadata). Full text inspected in paper.txt from https://arxiv.org/pdf/2607.04527.pdf, v3, 5 December 2026. The preprint header itself has a placeholder DOI. The three local links point at the prefetched originals.
Official research repository https://github.com/sparkailab/ascend at 9bc7504d5c623857d53f11f94989481fda428377 (verified against HEAD), GPL v3. No package installation or patient data needed.

| Paper location | Implementation at this revision | Benchmark relationship |
|---|---|---|
| Methods §2.1, Fig 1, SA Definitions 1–2, Algorithm 1 steps 1–8, Eqs (1),(2), SB Lemmas 1–3 | R/ascend.R:168–209 ci_pval, iamb, 281–321 z_pool, nearest_anc, build_S, 413–423 pool refresh | Retain the blanket learner, expand candidate non-descendants using a proposed order, guard the union on both sides. A proposed order is fallible. |
| SA Algorithm 1 steps 9–24, R1–R3, SC Implementation Details | R/ascend.R:323–392 sweep, BH, activation/deactivation votes | Keep guarded pair tests, replace irreversible witness voting with cohort-aware order and signed edge inference. |
| SA Algorithm 2, Fig 6, SB Theorems 1–3 | R/ascend.R:138–161 topo_order, try_edge, 394–411 closure, 473–481 true_ancestral | Strict DAG only, score all reachable ordered pairs. No claim of exact CI, completeness or soundness in finite samples. |
| §3.1, SD Eq (3), Fig 7, Table 4 | R/ascend.R:40–133 sim_dat, R/sim_tiers.R:44–103 | Extend standardized background and topological sampling to matched multi-cohort SEMs with varying innovation power and shared signed effects. |
| §2.2, SE, SF, Table 11 and SK Fig 15 | benchmarks/grn_multi/R/scoring.R score_one, R/eval_metrics.R pair_states and eval_ancestral, analysis/orientation_analysis.R | Strict directed claims, separate direct and ancestral errors. Shared parents, reversals and propagated mistakes motivate scoring signed total response too. |
| §3.2, Discussion, SJ–SK and Tables 22–23 | realdata/drosophila/dgrp_controls.R, realdata/yeast/yeast_trigger_bfcs_ascend.R, analysis/tier_sensitivity.R | Upstream and downstream tier labels are given. No hidden tier relabelling, no clinical decision or real intervention claim. |

The twelve main-paper cells vary n, sparsity and explained variance with 20 background and 15 foreground nodes. The extended evaluation includes nonlinear, noisy, hidden-variable, tier-error and sample-size sweeps. The benchmark is a new finite-sample linear arm. It does not reproduce those tables or assume that associations establish biological causality in real patients. The preprint has no clinical dosing or device safety constraint.
