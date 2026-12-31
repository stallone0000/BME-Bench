# Private Stage 0 record

Haonan Wang, Qixiang Zhang, Lehan Wang, Xuanqi Huang, Xiaomeng Li. “Neurons: Emulating the Human Visual Cortex Improves Fidelity and Interpretability in fMRI-to-Video Reconstruction.” Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2025, pp. 18367–18376. [Full text, arXiv:2503.11167v3](https://arxiv.org/pdf/2503.11167v3.pdf). Seed DOI field empty.

Official repository https://github.com/xmed-lab/neurons at verified HEAD `3a995d9550e3d8274757280f221ac9a56bde7cf9`. The three local links point to the prefetched PDF, extracted full text and read-only source tree.

## Paper to implementation

| Paper | Code and correspondence |
|---|---|
| §3.1, Fig. 2, App. A | `tasks_construction/find_key_obj.py` functions `calculate_center` and `select_key_objects_for_video` rank motion with semantic priority and size filtering. Caption/tag JSON and downloaded masks supply upstream annotations. `tasks_construction/gen_GT_clip_embeds.py` prepares targets. |
| §3.2, App. B.1, Eqs. 5–7 | `model_variants/BrainModel_neurons.py` implements RidgeRegression, BrainModel, BrainDiffusionPrior, PriorNetwork and MotionProj. `utils.py:163–206` implements mixing and bidirectional contrastive loss. `train_neurons.py:390–453` connects voxel mixing, vision/text alignment and prior loss. One two-second observation maps to six frames at 3 fps. |
| §3.3, Fig. 3, App. B.2, Eq. 8 | `model_variants/BrainModel_neurons.py:28–115` uses scaled vision-query/text-key-value attention and separate segmentation and reconstruction heads over `model_variants/video_decoder.py:412` DecoderVideo. Eq. 8 describes binary cross-entropy, whereas `train_neurons.py:463` calls DiceLoss. |
| §3.3, Eqs. 1–4, Fig. b | MultiLabelClassifier and TextDecoder in the same brain module implement concept and GPT-2 prefix heads. `train_neurons.py:26–47,482–513` combines multilabel BCE, token cross-entropy, latent L1 and mask loss with staggered weights, plus prior and alignment terms. |
| §3.4, Fig. 4, App. D | `gen_decoupled_outputs.py:367–435` executes voxel decoding, prior sampling, motion projection, top concept conditioning and mask gain (binary mask plus one, divided by two) on VAE latents. `recon_keyframe_neurons_enhance.py` and `scripts/neuroclips_video_enhance.py:95–200` provide keyframes and conditioned synthesis. The paper describes 8 fps interpolation and 25 DDIM steps. |
| §§4–5, Apps. C, E | cc2017, three subjects, 2 s TR, 4 s BOLD offset, two training and ten test presentations. The checkout consumes preprocessed tensors in `train_neurons.py:64–121` and averages test repeats in `gen_decoupled_outputs.py:219–220`. `run_metrics.py` and `eval_metrics.py` cover N-way recognition, adjacent-frame CLIP consistency, SSIM and PSNR. §5 also evaluates masks, concepts and descriptions. |
| §6, Apps. F–G | Cortical mapping is a separate correlational analysis with limited subject diversity. No interventional or clinical safety threshold is specified. |

## Strong-fit decision

Blocked by static memory accounting. Stage 3 of `train_neurons.sh` uses `recon_keyframe_neurons.py:65,139–149,299` or `recon_keyframe_neurons_enhance.py:65,189–210,360`. Both use the same backbone dimensions as the separate stage e in `gen_decoupled_outputs.py`. The latter’s default hidden width is 4096 (line 77), sequence length 1, vision grid 256 tokens and channel width 1664 (lines 246–268). `BrainModel.backbone_linear` is constructed at line 244 of `model_variants/BrainModel_neurons.py` and used at line 300. The weight has 1,744,830,464 elements. Even two bytes per element require 3,489,660,928 bytes (3.25 GiB), or 6.50 GiB at FP32, excluding bias, activations, all other models and checkpoint loading. Batch size and phantom dimensions cannot reduce this fixed allocation.

`gen_decoupled_outputs.py:323–324` strictly loads the absent subject-specific brain_model_prior_last.pth. The repository also expects externally pretrained text, VAE and video networks. Shrinking the backbone would invalidate the trained projection and checkpoint shapes. Key-object selection alone processes pre-existing visual masks without decoding any fMRI. It cannot stand in for the central neural reconstruction mechanism. No weights were downloaded or runtime measurements claimed.
