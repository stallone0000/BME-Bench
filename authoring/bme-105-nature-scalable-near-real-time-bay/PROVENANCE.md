# Source record (private)

Patrick Varilly et al., “Scalable near-real-time Bayesian phylogenetics for outbreaks with Delphy”, Nature (2026), doi:10.1038/s41586-026-11012-6 (journal metadata from seed). Full text supplied and read is the earlier “Delphy: scalable, near-real-time Bayesian phylogenetics for outbreaks”, bioRxiv, 26 March 2025, doi:10.1101/2025.03.25.645253. The page and text references below use that version. Some displays disappear in the text extraction. No journal-only equation numbers are inferred.

Official core https://github.com/broadinstitute/delphy at 806e4fdc98e044217a001d3bc8c70bbd28538146 (local HEAD verified). Paper benchmarks instead identify build 2036 at 06a7ee4. The local links point to the prefetched originals. The institutional permission notice is preserved intact. No individual byline is in it.

## Concordance with core/

* Fig 1A–B, Methods pp 24–26, text 805–926. Timed bifurcations, root differences, ordered recurrent changes and maximal missing subtrees map to tree.h, phylo_tree.h, mutations.h, interval_set.h. Posterior ∝ parameter prior × ancestry prior × G × exact data indicator. G combines stationary root factors, exp(−∫λ) over informative site branches and off-diagonal event rates. See phylo_tree_calc.cpp calc_log_root_prior, calc_lambda_i, calc_log_G_below_root, evo_hky.cpp and evo_model.cpp. The benchmark specializes the explicit history to a single binary neutral marker, with observed tip conditioning and strictly forward times.
* Fig 1C–F, Methods pp 27–31, text 927–1197. Gamma site rates, strict clock, exponential demography and global updates in run.cpp. Node displacement, branch reform and guided regrafting in subrun.cpp, spr_study.cpp and spr_move.cpp. Missing-site pruning in phylo_tree.cpp and tree_editing.cpp. The log ancestry density −∫k(k−1)/(2N) dt − Σ_internal log N maps to coalescent.cpp calc_log_prior. Cell averaging and partition coupling are in scalable_coalescent.cpp, very_scalable_coalescent.cpp and tree_partitioning.cpp. This task uses the exact serial density for a demographic sensitivity change. pop_model.cpp supplies the pinned revision's step and log-linear population models, an extension to the paper's exponential model.
* Fig 2B–C and Methods pp 31–32, lines 1198–1293 are the primary target. Mapping tip sets to their MRCA in each draw, closest marked ancestor labelling and the upstream stem map to ancestral_tree_prober.cpp, tree.h and mcc_tree.cpp. Site-state changes along edges map to site_states_tree_prober.cpp. The prevalence ODE u'_b=(k_b−k u_b)/N and integrated survival solution map to generic_tree_prober.cpp generic_probe_tree and Pop_model::intensity_integral. Here the stem carries residual mass in a background class as in the pinned code. The benchmark asks for a joint distribution, with missing-only edges excluded from marker exposure, and progressive storage of joint posterior summaries. These extensions and the loss are benchmark design, not claims from the paper.
* Figs 3–7 and Benchmarks pp 34–39, lines 1374–1585 compare tree timing, posterior distributions, ESS/time, successive data cutoffs and simulations with constant/growing populations and 100–100000 tips. Uncertain dates can harm convergence, sparsity affects speed, and coarse time cells bias large-tree estimates. No clinical intervention limits are asserted. Use local simulated, precisely dated neutral trees only. Neither real records nor pathogen data, sequence inference, web UI, chain convergence or a reproduction of the full publication runs are needed.

## Port

Standard C++20 replaces logging, formatting, coroutine and container dependencies. Only the needed tree/traversal, grid model, event sweep, ancestry labelling and serial density source slices are vendored. See vendor.py for transformations. The independent test oracle uses separate event and integration code.

I cross-checked the unnumbered displays missing from extracted text against the linked PDF on pp 26 and 29–31. In particular, the merger product on p 29 uses the rate of the specified pair, while the survival integral uses the number of all pairs. The cell model on p 30 averages counts and population separately. The exact path here avoids that approximation. The generic probe port retains upstream sorting, active bundle indexing, inter-probe survival, accumulation and retirement. It integrates inverse population on event intervals in place of upstream's auxiliary uniform cells.

* PDF SHA-256 `37f47e88c31666018c0c743a60bceb6dbbdc93a095cb0158e7682d3d01879b02`
* Extract SHA-256 `7cf02276d08907e7f98aee62be050469e08b5056c00bb9721b99cdc32b7243c7`
* Seed PDF URL https://www.biorxiv.org/content/biorxiv/early/2025/03/26/2025.03.25.645253.full.pdf

## Role A repair

Rechecked the links, both SHA-256 digests, upstream HEAD, the explicit history and missingness definitions, exact coalescent and prevalence sections and simulation regime against the prefetched materials. The new fifth panel feature is a benchmark extension of the across-tree curve summaries in Fig. 2B–C and Methods pp. 31–32. It measures dependence between early and late joint probabilities from the same history. The installed driver obtains both periods from generic_tree_prober.cpp, with events from ancestral_tree_prober.cpp and demographic reweighting from coalescent.cpp and pop_model.cpp. Cross-time covariance and panel selection are engineering requirements introduced here.

## Second repair

Reverified the linked paper digests and core revision above. The benchmark varies topology frequencies, branch times, population curves and neutral marker histories across simulated draws. These are benchmark stress conditions for the within-tree measurements and across-tree summaries on pp. 31–32. They do not represent fitted patient or outbreak data. The paper and source mapping above remains unchanged.

## Weighted progressive display repair

The seed links, source revision and full-text hashes above were rechecked. The source analysis uses the supplied 2025 preprint for the 2026 journal record. The line of descent from Methods pp. 31–32 and Fig. 2B–C is unchanged. Each posterior history contributes an entire jointly probed trajectory via the port of generic_tree_prober.cpp. The importance ratio uses the exact serial density from coalescent.cpp with pop_model.cpp on both population curves. Bounded positive cache weights, prefix-specific reweighting, five losses and the numerical optimizer in solution/panel.cpp are benchmark extensions. The full ensemble remains the target at every cache size.
