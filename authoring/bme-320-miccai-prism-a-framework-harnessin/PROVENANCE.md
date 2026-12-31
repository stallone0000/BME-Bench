# Private Stage 0 review

Haoyang Su, Jin-Yi Xiang, Shaohao Rui, Yifan Gao, Xingyu Chen, Tingxuan Yin, Shaoting Zhang, Xiaosong Wang, and Lian-Ming Wu. “PRISM: a framework harnessing unsupervised visual representations and textual prompts for explainable MACE survival prediction from cardiac cine MRI.” arXiv:2508.19325v2 [cs.CV], 29 January 2026. [Paper](https://arxiv.org/pdf/2508.19325.pdf). The seed lists MICCAI 2026 and supplies no DOI. The linked manuscript identifies itself as an arXiv preprint. The repository's MICCAI proceedings citation covers the separate CTSL paper. MICCAI publication of PRISM is unconfirmed.

Official repository from the paper's Code availability declaration, https://github.com/hoyant-su/prism. Local HEAD verified at `2cdab1bb80e4d06662b8f6167c8f5d8100f00c9c`. The PDF, text and checkout are symlinks to the prefetched originals.

## Paper and implementation

Paths starting with S/ below are relative to `ssl_pretraining/`.

| Paper | Code and correspondence |
|---|---|
| §2.1, Eq. 1 | `preprocess/optical_flow_crop.py` computes pairwise Farnebäck flow. The code thresholds magnitudes and averages motion centers on the middle slice, then crops all slices. The paper describes full-volume motion and a 96-pixel window. |
| §2.2, Eq. 2, Fig. 3 | `S/train/train_distill.py` selects `S/models/backbone/DINO_pretrain/DINO_distill.py`. Its SAX student and three LAX teacher passes use `S/models/backbone/visual_encoder.py`. The selected forward computes centered teacher log probabilities against student probabilities. It omits the explicit InfoNCE term of Eq. 2. |
| §2.3, Eqs. 3–6 | `S/models/head/routing_module.py` maps pooled masked embeddings to four sigmoid weights. `S/models/head/projector_fix.py` tokenizes prompts, attends to flattened cine features, combines grouped categorical embeddings and projects a detached visual reference. The active router supplies embedding lookups, without a contextual BERT forward. |
| §2.4, Eqs. 7–9 | `S/utils/relation_loss.py` orders image pairs relative to an anchor using EHR distances. This differs from the printed cross-modal squared-distance hinge. `S/train/train_projector.py` uses cosine distance, margin 0.2 and adds 0.05 times reference MSE. |
| §§2.5–2.7, Eqs. 10–14, §§3.1, 3.4 | `S/feature_gene/FT_survival_prediction_feature.py` exports projected features. `finetune_survival/features/utils/dl_based_df_split_IECV.py` and `finetune_survival/CTSL_Cox/train_CTSL_Cox_IECV.py` handle cohort splits, feature selection, penalized Cox fitting with optional strata, partial hazard and censored concordance. The script scores binary ROC AUC on Mace, unlike the time-dependent Eq. 14. |
| §§3.2–3.3, Figs. 6–8 | `S/models/head/projector.py`, `S/utils/prompt_attn_visual.py` and `finetune_survival/CTSL_Cox/configs/PRISM_infer.yaml` support attention visualization and prompt-specific feature selection. The six-wall, four-phase analysis and cohort attributions are reported interpretations. |

The study uses anonymized noncontrast cine and structured EHRs with right-censored MACE follow-up. It compares within-center training against training on the other three centers with fixed test sets across GLCCM, AZCCM, RJCCM and TJCCM. Follow-up varies markedly. §3.5 describes a missed late event at 78 months. The study gives no therapeutic control limits.

## Gate decision

Skip for an incomplete offline learned inference path. Static checks at the pinned revision found the following.

- Stage I imports absent `models.backbone.compare_models.uniformer` and configures an absent `uniformer_base_k400_8x8_partial.pth`.
- `S/train/train_projector.py` lines 215–236 load the distilled backbone and external `prompt_mapper_epoch1976.pt`, then freeze the router. No router trainer or saved router is present. The projector also expects a local tokenizer.
- `S/feature_gene/FT_survival_prediction_feature.py` lines 49, 163, 179 and 217–222 require a missing prompt injection module and leave the Stage II checkpoint path empty. No checkpoint files or derived feature CSVs are included. The inference YAML points to a previous run's CSV.

Synthetic cine can exercise the motion crop but cannot supply the missing learned prompt and cine alignment. Random weights or a hand-built motion-to-Cox substitute would lose the central learned mechanism. Section 2.7 describes 50 epochs with four H100 GPUs for Stage II. The release supplies no deterministic trained path for the requested budget. This is a source and artifact finding. No runtime or memory measurement was performed.
