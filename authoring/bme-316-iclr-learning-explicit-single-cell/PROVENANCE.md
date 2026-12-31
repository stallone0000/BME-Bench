# Private grounding record

Jan-Philipp von Bassewitz, Adeel Pervez, Marco Fumero, Matthew Robinson, Theofanis Karaletsos, Francesco Locatello. “Learning Explicit Single-Cell Dynamics Using ODE Representations.” ICLR 2026, conference paper. arXiv:2510.02903v2, 4 March 2026. https://arxiv.org/pdf/2510.02903v2.pdf . Seed DOI empty.
Official https://github.com/czi-ai/cell-mnn at ce2273e5fe6230035158c6a5bef09c8de5c0d20e (verified HEAD). Local paper.pdf, paper.txt and upstream-repo are links to the prefetched originals. No external data or checkpoints.

| Paper | Code at pinned revision | Benchmark use |
|---|---|---|
| §2, Fig. 1, §4.1 and App. E | lib/data/data_preprocessing.py:get_data, lib/data/data_loading.py:MnnDataset, train_mnn.py | Destructive time marginals in five PCA dimensions. New synthetic replicate microcultures allow repeated sampling of a population, never cell trajectories. |
| §2.1 pp.3–4 unnumbered local operator and exponential, Apps. C–D | lib/model.py:forward, encode, decode_trajectory (116–190), construct_A | Direct reuse of batched matrix exponential, state and derivative decoder. Feed the full local generator in column convention directly to the decoder. Avoid eigenvector ambiguity and the row transforms of forward. Replace learned MLP encoder with an inverse problem conditional on observed entry maturity. |
| §2.1 Eq. (1), App. B, §§4.2–4.3 | lib/model.py:training_step, lib/metrics/mmd.py:MMDLoss, lib/data/data_loading.py:MixedDataset, data/inflate_data.py | Vendored biased Laplace MMD² evaluated on late distributions. Use repo clamp after dimension normalization. No Lightning training, loss discount, pooled dataset training or determinant penalty. |
| §4.1 and App. G | lib/metrics/emd.py:compute_wasserstein, lib/model.py:validation_step | Exact equal-mass Euclidean W1 via assignment at a held-out time. |
| §2.1 p.5 unnumbered w, §4.4 Fig.4/Table 2, Apps. F/H | lib/interpretability.py:predict_gene_interaction, validate_on_trrust.py:filter_for_interaction, lib/model.py:encode | Reuse PCA lift and source weighting, per-cell signed contributions on anonymous channels. Fix one conserved coordinate, a stronger convention than a free null direction. Score signed magnitude errors against phantom truth, no database lookup. |

The ethics statement (p.11) treats interactions as hypotheses, not clinical or experimental evidence. No clinical control, sequence design, named target or intervention is involved. The test evaluates computational recovery of synthetic differentiation dynamics. MIT organizational copyright and permission notice preserved. The scaled experiment implements the core operators, not a reproduction of model training or the empirical numbers.
