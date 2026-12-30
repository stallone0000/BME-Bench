# Private source record

Yunhak Oh, Yoonho Lee, Junseok Lee, Namkyeong Lee, Sang-Yeon Hwang, Yinhua Piao, Hyomin Kim, Seonghwan Kim, Jaechang Lim, Woo Youn Kim, Sungsoo Ahn and Chanyoung Park. **scTrilemma: Balancing Identity, Invariance, and Fidelity in Single-Cell Representation Learning**. 40th Conference on Neural Information Processing Systems (NeurIPS 2026), arXiv:2609.38840v3, 15 Nov 2026. https://arxiv.org/pdf/2609.38840v3.pdf . No DOI in seed. Full text in paper.txt and paper.pdf (44 pages). Official source https://github.com/yunhak0/sctrilemma at cf906e7ee3b721e850d87ef2bec154324b526993 (local HEAD checked). All three inputs are symlinks. No license notice found in the repository root or copied modules. Check redistribution rights before external release.

## Correspondence

Paths in the model column below are relative to src/sctrilemma/ unless prefixed with / for the repository root.

| Paper | Code | Use |
|---|---|---|
| §§3.1–3.2, A.1.2, B.2 | data/context_dataset.py (lines 740–749), inference.py _preprocess_cell_batch, model/modules.py GeneEmbeddingNetwork, model/vae.py _CrossAttentionBlock, _FeedForward, encode, _reparameterize | full targeted panel replaces stochastic 4096-position crop. CP10K log1p, RMS-normalized cross attention and residual SwiGLU, diagonal posterior and eval-mode means |
| §4.1 Eq (2), Fig 2b, F.1 | model/vae.py raw_proj, expr_mod, encode | learned gene identities multiplied by sigmoid expression features |
| §4.2 Eq (3), Fig 2c, F.2 | model/vae.py get_representation, get_decoder_query_representation, z_query_gate, decode | common posterior mean pool, gated gene queries and full memory in every readout |
| §3.2 Eq (1), B.1, B.7 Alg 1 | model/loss.py ZINBLoss, model/vae.py forward/decode, model/vae_module.py _compute_kl_loss, _compute_recon_loss | private train.py uses upstream ZINB, per-gene dispersion and crop library, equivalent diagonal KL, reduced schedule |
| §4.3 Eq (4), B.3 Eq (5), B.6–7 Alg 1, E.3 | preprocessing/calculate_pseudobulk.py calculate_donor_pseudo_bulk, preprocessing/build_tissue_codes.py soft_assign, model/vae.py _project_tissue_code and encode | private training computes donor log mean CP10K, fits eight instead of 32 centroids and soft codes, applies learned KL prior only. No target-side code injection |
| §§5.1–5.3 Fig 4, E.1 | /experiments/fig4_interventions/run_interventions.py encode_batch, decode_tokens, pooled, donor_centering, centroid_shrinkage, refine_all | replace single-demand posteriors with one joint test-time intervention. Native frozen inference and shared readout retained |
| §5 RQ2–4, A.2, C.3–6 and D | /experiments/table2_joint/{joint,context_metrics,deg_concordance}.py, /experiments/reconstruction/score_agreement.py | adapted to paired noiseless phantom references for state, context and expression errors, including within-lineage log CP10K contrasts |

The 62.6M pretraining cells, 89 held-out datasets (30.4M cells), common five cohorts, matched single-cell/nucleus assays and checkpoint are not required here. The miniature experiment tests the §5.3 intervention mechanism in the lower-resource setting raised in G. It does not reproduce release scores, infer patient outcomes, or assume that removing every donor difference is desirable. No clinical therapy or safety threshold in this paper. Technical corruption and the five error measures are benchmark extensions. Project model files are anonymized, the class is renamed, and only the ZINB part of loss.py is retained.
