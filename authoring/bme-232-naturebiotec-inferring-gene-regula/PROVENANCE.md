# Private source record

Qiuyue Yuan and Zhana Duren, “Inferring gene regulatory networks from single-cell multiome data using atlas-scale external data”, Nature Biotechnology (2025 issue, online 12 April 2024), DOI 10.1038/s41587-024-02182-7. The supplied full text is the 9 August 2023 Research Square version “Continuous lifelong learning for modeling of gene regulation from single cell multiome data by leveraging atlas-scale external data”, 10.21203/rs.3.rs-3236310/v1. Its version notice points to the same journal DOI. The Methods references below are to that local text, not a claim to have the typeset journal PDF.

Official repository https://github.com/durenlab/linger at 17dd9c17d0f18dd613f96549fdaee8b8fcd07a9b (HEAD verified locally). Paths relative to code/lingergrn-1.106/LingerGRN. Local symlinks point at the read-only prefetched material.

| Paper text lines and mechanism | Source and use |
|---|---|
| Fig. 1 and Results 490–546, Methods 2354–2412, per-TG 1 Mb TF then RE panel, bulk network, two ReLU layers, scalar expression | LINGER_tr.py Net 23–42, sc_nn 55–116. transfer.py retains Net, replaces filesystem and chromosome matching with aligned synthetic atlas checkpoints. |
| Methods 2413–2653, single-cell objective terms (1)–(4), motif block graph and normalized Laplacian, Fisher-weighted first-layer displacement | LINGER_tr.py 45–52 EWC, 86–97 graph, 144–173 first-layer transfer and trace. transfer.py retains EWC and the graph normalization in double precision. The training loop actually comments out EWC and uses an inner product. Here the explicit squared displacement helper follows the text and the graph trace acts on the change. |
| Methods 2654–2663, signed feature contributions and mean absolute cis/trans strengths, TF–RE embeddings | LINGER_tr.py 179–183 DeepExplainer, LL_net.py 46–48 and 105–130 get_TF_RE, 622–684 cis_shap/trans_shap. edges.py retains the cosine kernel and reduction. Use repository cosine instead of paper PCC. Replace approximate explainer with exact one-background coalition audit. |
| Methods 2664–2751, cell-specific context and cis/trans routing, PBMC pseudo-bulks 2885–2902, Results Figs. 2–4, Discussion 2 | LL_net.py 434–483, 877–917, 1134ff and pseudo_bulk.py. Context here is a query pseudo-bulk. Score expression, binding and separate regulator contributions, motivated by the distinction between expression and network agreement. No claims of reproducing ChIP-seq, eQTL, capture Hi-C, AUPR-ratio results, GWAS or clinical validation. |

This is an inverse-problem extension. Synthetic local signed shifts, imperfect triplet registration and the observation law are benchmark additions, not original paper claims. No intervention or patient safety protocol is specified by this computational paper. Use numerical consistency, finite values and admissible first-layer changes as hard invariants. The upstream MIT notice is retained verbatim with its project-only copyright holder.

## Round 1 extension

Checked the same upstream revision and the original Net, EWC, graph normalization, cosine kernel and edge reduction again. The two signed transfers represent the two context-specific networks. Synthetic pseudo-bulk rows have a conditional Gaussian accessibility model and independent dropout. Each incoming context is evaluated on fresh paired profiles. The shared target readout uses two serial linear mixing stages on a matched profile, plus a registration-dependent instrument offset and trivariate library errors. These are explicit benchmark modeling assumptions. No sample-level experimental kinetics, clinical performance claims or named biological targets are inferred from the paper. The discrete posterior and causal state dictionary are implementation choices specific to this benchmark.

## Round 2 extension

Verified the pinned repository HEAD again and retained both frozen source prefixes. The returned program modifies the first layer of the same upstream network. The binding slice from LL_net.py now also enters the probability law for the next response of that context. The two source draws use the EWC and motif-graph energies above. Exact signed allocations and mean absolute summaries are audited at every release.

The exposure modes, signed within-class changes, transport of cohorts with their own programs, instrument offsets, delays and correlated chamber noise are synthetic benchmark assumptions. They do not imply that a measured regulatory response follows these transition probabilities, that normalized RNA is a conserved quantity, or that these instrument parameters were estimated from a clinical study. Conservation applies to the cohort fractions in each chamber. No real treatment, protocol, patient inference or experimental manipulation is involved.
