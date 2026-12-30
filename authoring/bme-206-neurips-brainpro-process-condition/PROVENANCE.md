# Private grounding and fit review

Yi Ding, Muyun Jiang, Weibang Jiang, Shuailei Zhang, Xinliang Zhou, Chenyu Liu, Shanglin Li, Yong Li and Cuntai Guan. **BrainPro: Process-conditioned Pretraining with Topographic Retrieval for Large EEG Models**. 40th Conference on Neural Information Processing Systems (NeurIPS 2026), 2026. arXiv:2509.22050v4, 19 November 2026. [Manuscript](https://arxiv.org/pdf/2509.22050v4.pdf). No DOI supplied.

[Official repository](https://github.com/yi-ding-cs/brainpro), checked HEAD 776d73efa7718c2bd6675581dbcbb7f04870596d. The three relative entry names paper.txt, paper.pdf and upstream-repo here link to the prefetched originals. No training data or weights redistributed. CBCR License 1.0 restricts redistribution/use to non-commercial purposes. The institutional copyright, terms and disclaimer are retained verbatim. No endorsement implied.

## Reading map

M below means `script/models/BrainPro/BrainPro.py`, the training implementation, distinct from the top-level inference file.

| Paper location | Implementation in the pinned tree |
| --- | --- |
| §§1–2, §3.1 Fig. 1, Algorithm 1 lines 1–5 | `script/pretraining_data.py` make_metadata and canonical_channels, `script/engine_pretraining.py` group_and_trim_channels and random_masking, M:331–388 patchify_on_eeg, apply_maks, unpatchify_on_eeg. Cue is protocol metadata, no emotion inference. |
| §3.2 Fig. 2, App. A (13), B (14–18) | M:28–85 Encoder, 118–150 TemporalConv, 226–330 Patcher, Attention and Transformer. Time-preserving 15/3/3 convolutions then temporal tokens and pre-norm attention. |
| §3.2 (1–5), App. D.2–5, F, Q.3, Q.6 | M:152–224 SpatialLearner fine and coarse banks, region one-hot counts, means, GELU and GroupNorm, concatenation. `script/channels.py` predefined_channels, grouping and align_eeg. The release uses canonical names/alias tables, not a runtime Euclidean search. One-based indices, Z channels have area zero and are omitted only from coarse retrieval. Code puts coarse first. |
| §3.3 (6–8), Algorithm 1 lines 6–14, App. Q.2, Q.5 | M:372–417 BrainProPreTrain.forward, shared last, active index 0/1/2, inactive tensors detached, M:572–579 and 594–611 margin 0.1 and sum of three penalties. |
| §3.4 (9–12), Algorithm 1 lines 15–23, App. G.1–4 | M:86–116 Decoder and 372–417 active then shared concatenation, retained channel slice. M:581–611 brain_region_aware_reconstruction_loss and loss_fun_enhanced. `script/pretraining_data.py` make_metadata, `script/channels.py` channel_mask, `script/engine_pretraining.py`:236–243, 280–320 select priorities including uniform ones for residual. MSE includes unmasked samples. `configs/pretraining.json`, `pretrain.py` optimizer and schedule. |
| §§4.1–8, App. C, G–K and Q | `script/engine_downstream.py`, `configs/downstream.json`, M:419–505, `script/dataset_downstream/`. Nine datasets, six families, five-seed held-out binary ACC-B/AUC-PR/AUROC and multiclass ACC-B/kappa/weighted F1. Tables 2–3 contrast retrieval, cue, weighting, separation and branch combinations. §4.7 and Table 13 motivate incomplete montage tests. No claim that all diagnostics ship as scripts. |

## Fit boundary

The implementable system is the masked multi-montage EEG reconstruction subsystem, including both spatial resolutions and cue-dependent branch pairing. Retain the 60/24 template, 10 s at 200 Hz, nonoverlapping 20-sample masks near 50%, 100 µV scale, retained-channel objective and two-resolution nonlinear representation. Replace the learned temporal and decoder weights with a calibrated signal inverse on deterministic phantoms. Use the adjoint of the linear retrieval maps as calibrated scalp patterns. Source dynamics, instrumentation faults and branch-resolved test targets are benchmark extensions. They are not results claimed by the paper. The experiment does not retrain a foundation model (App. G.5, 360 A800 GPU-hours) or reproduce downstream classification. The selected real operators can run without a checkpoint, timm, training corpus or GPU.

App. R–S and the checklist caution that process groupings are coarse, residual data heterogeneous, EEG sensitive, and standalone high-stakes use inappropriate. No patient data, diagnosis, clinical thresholds or intervention are involved. The amplitude guard follows §4.1 and the repository's preprocessing rejection scale.

## Trim audit

* environment/channels.py comes from script/channels.py lines 1–3, 6–9, 98–195 and 240–250 with line endings normalized and a stale count fixed.
* environment/spatial.py embeds M:152–224 with dependency trimming and comment corrections. The editable class extension starts after the frozen methods.
* environment/window.py includes M:340–371 and 581–591, with the masked input path extracted from forward. The token is fixed at zero. The metadata and branch-selection adapters are new.
* The trained decoder, full channel alias tables and downstream dataset configurations are excluded. Inputs are already uniquely matched, following the retained-montage convention of Appendix Q.6.

## Round 1 scope

The pinned tree, license and mapping above are unchanged. Round 1 keeps the extracted spatial forward operator, bank pairing, canonical grouping, upstream 20-sample masking and regional reconstruction loss on the scoring path. The streaming callback, source and instrument phantoms, two-frequency pilot, time-varying fractional channel delays, baseline state, resynchronization and operational error ceilings are engineering extensions. These are synthetic stress tests of the masked reconstruction subsystem. They do not report clinical performance or a model training result.

## Round 2 scope

The commit and extracted CPU code are unchanged. The reference simulator now explicitly passes packetized voltages through MaskedWindow. The grader calls brain_region_aware_reconstruction_loss with T=8.0 and the retained region priorities. It runs both spatial branches through the original nonlinear layers on three pairs of complete recordings. These paths are checked in audit.py. The calibration and per-frame output dimensions are preserved.

The buffered re-referencing stage, feedback compensation, direct cable transients, delayed rebound, motion maps, coupling equations and numerical limits are engineering choices for a synthetic wearable phantom. The near coincidence of rebound and neural topographies is a deliberate identification stressor. Neither the upstream project nor its paper is being credited with this front end. There are no human recordings or clinical claims.
