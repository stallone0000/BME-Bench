# Private Stage 0 review

Bowen Jing, Mihir Bafna, Anisha Parsan, Heyuan Michael Ni, David Kwabi-Addo, Bryan Bryson, Adam Klivans, and Bonnie Berger. “SwitchCraft: A Programmatic Framework for Designing State-Switching Proteins.” Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 2026. [Author manuscript, arXiv 2605.31236v1](https://arxiv.org/pdf/2605.31236v1.pdf). The seed supplies no DOI.

[Official repository](https://github.com/bjing2016/switchcraft) at verified HEAD `67ffc0d155112624b557ea14dc55dbb9ac703933`. Local links `paper.pdf`, `paper.txt` and `upstream-repo` point to the prefetched originals.

## Fit decision

The implementation contains a substantive engine. Its required checkpoint conflicts with the resource policy. Every design in `switchcraft.py:101–119` starts with `_init_boltz`. Lines 15–40 select CUDA and invoke `Boltz1.load_from_checkpoint` on `boltz/boltz1_conf.ckpt`. Separately, `designer.py:19–20` deserializes `boltz/ccd.pkl` at import. The optional redesign flag controls LigandMPNN only.

The download definitions in `boltz/src/boltz/main.py:25–28,61–86` identify the [official artifact inventory](https://huggingface.co/api/models/boltz-community/boltz-1/tree/main). It lists 3,595,352,714 bytes (3.348 GiB) for the required confidence checkpoint and 345,859,128 bytes for the CCD. Neither file was found in the checkout, the shared models tree or a network-disabled container from `bmebench-base-compbio-gpu:arm64` (image ID `sha256:64f9c68ca8c8f15d009fc45f47d273299ff32a81459b44386c4b6537f32791e4`).

Stage 1 explicitly prohibits loading multi-GB foundation checkpoints. File size is an artifact measurement only. No weights were downloaded, and no peak memory or runtime is claimed. Fixed phantom distograms would remove the dependency of the predictions on the sequence being optimized. Independent scoring of precomputed structures would omit Algorithm 1. Stage 0 therefore stops before benchmark construction.

## Full-text mapping

| Paper | Corresponding source at the pinned revision |
| --- | --- |
| Fig. 1, §3 and §3.1, joint multistate objective | `switchcraft.py` functions `build_designer` and `_build_loss`, then `designer.py:254–284` evaluates each context through `boltz/src/boltz/model/model.py:256` (`get_distogram`) and combines state-specific and paired losses. |
| §3.1 Eq. 1, motif distance error and its opposing term | `losses.py:6–49`, `MotifLoss` and `AntiMotifLoss`. |
| §3.1 Eqs. 2–4, binding and opposing contact scores | `losses.py:124–177`, `LigandContactLoss` and `AntiLigandContactLoss`. |
| §3.1 Eqs. 5 and 6, inter-state divergence and intra-state contacts | `losses.py:86–122` (`ConfChangeLoss`) and `losses.py:51–68` (`ContactLoss`). |
| §3.2 Eqs. 7–10, Algorithm 1 and Appendix A.1 | `designer.py:229–371` covers the sequence representation, fixed positions, per-state forward calls, backward pass and four stages. `utils/mydesign_utils.py:215` defines `Annealer`. The paper gives 240 steps. The source uses a final temperature of 0.01 versus 0.005 in A.1. |
| Appendix A.3 and Algorithm 2 | `utils/motif_utils.py` functions `get_motif_scaffold_templates`, `merge_motif_specs`, `load_motif_spec` and `sample_motif_mask`, with inputs under `motifs/`. |
| Fig. 2, §§4.1–4.2, A.2 and B.1–B.2 | `tasks/pos_allostery.yaml`, `tasks/neg_allostery.yaml`, `tasks/motif_switching.yaml`, and motif alignment routines in `analysis/eval_allostery.py`. B.1 specifies a 0.5 Å minimum mean difference while §4.1 describes a difference above 1 Å. |
| §§4.3–4.5 and B.3–B.5 | `analysis/eval_ligandmodification.py`, `analysis/eval_inducedbinding.py`, `analysis/eval_liganddiscrimination.py` process predicted ensembles. The latter two have corresponding task YAMLs. `designer.py:200–225` generates five samples per state for evaluation. The paper evaluates within-state consistency, between-state separation and interface confidence where applicable. |
| §4.6, A.4 and Algorithm 3 | The biosensor case study adds insertion-site selection. No corresponding insertion routine was identified in this revision. |
| §5, B.6–B.7 and impact statement | Controls, ablations and preliminary experimental observations are paper evidence. The repository describes in silico reproducibility. The predictive criteria do not establish clinical safety or efficacy. |
