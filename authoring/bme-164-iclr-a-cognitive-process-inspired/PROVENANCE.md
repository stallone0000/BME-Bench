# Provenance & Stage 0 Strong-Fit Gate Audit

## Paper Metadata
- **Task ID**: `bme-164-iclr-a-cognitive-process-inspired`
- **Subdomain**: `T07_NRE` (Theme 7: Brain, Neural and Rehabilitation Engineering)
- **Title**: *A Cognitive Process-Inspired Architecture for Subject-Agnostic Brain Visual Decoding*
- **Authors**: Jingyu Lu, Haonan Wang, Qixiang Zhang, Xiaomeng Li (HKUST; Shenzhen Loop Area Institute)
- **Venue / Year**: ICLR 2026 (`arXiv:2511.02565v2`, 24 Feb 2026)
- **Paper URL**: `https://arxiv.org/pdf/2511.02565v2.pdf`
- **Official Repository**: `https://github.com/xmed-lab/vcflow`
- **Pinned Commit SHA**: `3499d9a29d80180b83debb4f7c413bf733a14f28`
- **Authorized Base Image**: `bmebench-base-neuro-signal:arm64`

---

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Mapping

| Paper Section / Equation / Algorithm | Core Mechanism | Upstream Repo File(s) & Symbols |
|---|---|---|
| §3.1.1, Eq. (1), App. A.3 (Table 3) | HCP-MMP 31-ROI visual cortex partitioning into Early (`V1–V4`), Dorsal (`V3A, V3B, V6, V6A, V7, IPS1, LO1–3, FST, MT, MST, V3CD, V4t, PH, IP0`), Ventral (`FFC, PIT, V8, VMV1–3, VVC, PHA1–3, TE2p`) | `train_vcflow.py:prepare_masks()` (L195–231), `recon_keyframe_vcflow.py:prepare_masks()`, `recon_keyframe_vcflow_enhance.py:prepare_masks()` (loads external `NSD/vc_masks.npy`, absent from repo) |
| §3.1.2, App. A.2 Eq. (11), App. A.7 | Brain Model: UK Biobank pretrained fMRI-PTE ViT backbone (`E_brain`), DALL-E 2 Diffusion Prior (`F_brain`), and Cross-Attention Fusion for Early/Ventral/Dorsal streams (`F_early, F_ventral, F_dorsal`) | `model_variants/VCFlowModel.py:fMRIBackbone` (L483–554), `load_fmri_backbone()` (L422–448, loads missing `./ckpt/fMRI2fMRI_UKB/checkpoint_120000.pth` & `fMRI_AutoEncoder.yaml`), `model_variants/fmrienc_src/transfomer_models_vcflow.py:fMRI_Autoencoder`, `model_variants/fmri_recon_decoder.py:MaskDecoder`, `VCFlowModel.py:BrainDiffusionPrior`/`PriorNetwork` (L563–992), `VCFlowModel.py:Fusion` (L167–218) |
| §3.1.3, App. A.1 Eq. (9)–(10) | Hierarchical alignment to OpenCLIP `ViT-bigG-14` layers `(14, 26, 44)` via BiMixCo contrastive loss | `train_vcflow.py:add_hook()` (L233–257), `utils.py:mixco()` & `mixco_nce()` (L147–186) |
| §3.2.1–3.2.2, Eq. (2)–(7) | SARA: Redistribution layer prepending 16 learnable preference/register tokens (`T_subj`) to separate subject-specific vs semantic tokens (`T_sem`), trained with `L_align` (BiMixCo), `L_generic` (adjacent-subject symmetric InfoNCE + MSE consistency), `L_subj` (subject CE) | `model_variants/VCFlowModel.py:RedistributionHead` (L103–165), `train_vcflow.py:pairwise_distance_loss()` (L49–72), `mse_loss_for_consistent_embeddings()` (L28–46), `train_vcflow.py` (L671–755) |
| §3.3, Eq. (8), App. A.4–A.5 Eq. (12)–(16) | HED: Multi-label concept classification (`L_cls`), GPT-2 prefix captioning (`L_caption`), text-driven key-object segmentation (`L_seg` Dice) & blurry video latent MAE (`L_motion` against SD v1.5 VAE), with sinusoidal progressive loss schedule `w = 1 + 9|sin(C/T * pi)|` | `model_variants/VCFlowModel.py:MultiLabelClassifier`, `TextDecoder` (loads `gpt2`), `TextDrivenDecoder`, `MotionProj`, `model_variants/video_decoder.py:DecoderVideo`, `train_vcflow.py:log_weight()`/`get_loss_weights()` (L74–90) & L758–851 |
| §4.1–4.2, App. B | Multi-stage training on DIR, GOD, NSD, and CC2017 fMRI-video datasets (fs_LR 32k surface unfolded to 256×256, 6s HRF shift) | `animatediff/data/dataset_DIRGOD.py`, `model_variants/VCFlow_dataset.py`, `download_dataset.py` (`Wilde123/VCFlow_dataset`), `train_vcflow.sh` |
| §4.3, App. A.6 | End-to-end video decoding via unCLIP6 + SD v1.5 VAE + GPT-2 + BLIP-2 OPT-2.7B + AnimateDiff UNet3D + SparseControlNet; evaluation via ViT-base, VideoMAE-Kinetics, CLIP-B/32, CLIP-L/14, SSIM, PSNR | `recon_keyframe_vcflow.py`, `recon_keyframe_vcflow_enhance.py`, `caption_keyframe.py`, `caption_keyframe_enhance.py`, `scripts/neuroclips_video.py`, `scripts/neuroclips_video_enhance.py`, `eval_metrics.py`, `run_metrics.py` |

---

## Stage 0 Strong-Fit Gate Decision: `SKIP_NON_FIT`

This repository fails the Stage 0 Strong-Fit Gate on multiple mandatory criteria and MUST be skipped rather than force-fitted:

1. **Strict dependency on >25 GiB of external pretrained foundation weights and datasets (cannot run offline within `<= 3.0 GiB` RAM+VRAM and `<= 120s`)**:
   - Stage 0–2 training (`train_vcflow.py`) requires: UK Biobank pretrained fMRI-PTE (`./ckpt/fMRI2fMRI_UKB/checkpoint_120000.pth` + `fMRI_AutoEncoder.yaml`), OpenCLIP `ViT-bigG-14` (`laion2b_s39b_b160k`, ~10 GiB), MindEye2 (`last.pth`), Stable Diffusion v1.5 VAE (`runwayml/stable-diffusion-v1-5`), `GPT-2`, and multi-GB HuggingFace dataset `Wilde123/VCFlow_dataset` (CC2017/DIR/GOD).
   - Stage 3–6 inference/evaluation (`recon_keyframe_vcflow*.py`, `caption_keyframe*.py`, `scripts/neuroclips_video*.py`, `eval_metrics.py`) additionally requires `unclip6_epoch0_step110000.ckpt`, `sd_image_var_autoenc.pth`, `Salesforce/blip2-opt-2.7b`, SD v1.5 UNet3D + AnimateDiff motion module + SparseControlNet, `google/vit-base-patch16-224`, `MCG-NJU/videomae-base-finetuned-kinetics`, `openai/clip-vit-base-patch32`, and `openai/clip-vit-large-patch14`.
   - Even required non-weight repository files (`NSD/vc_masks.npy`, `ckpt/fMRI2fMRI_UKB/fMRI_AutoEncoder.yaml`, `configs/NeuroClips/control.yaml`, `configs/inference/inference-v1.yaml`) are absent from the cloned repo.
2. **Model scale and incompatible ARM64 stack**:
   - Core upstream modules (`fMRIBackbone` + `RedistributionHead` ~180M params at 1664-dim + `BrainDiffusionPrior` 256×1664 + `TextDrivenDecoder` + `TextDecoder`) are designed for 3-stage 150-epoch distributed fp16 deep-learning training, exceeding the 3.0 GiB unified memory cap once instantiated with optimizer states and foundation encoders.
   - `bmebench-base-neuro-signal:arm64` lacks `diffusers`, `transformers`, `open_clip`, `dalle2_pytorch`, `omegaconf`, `accelerate`, and `xformers==0.0.22.post7` (pinned to legacy CUDA/x86 wheels incompatible with ARM64 PyTorch 2.14.1+cu130).
3. **No standalone deterministic BME algorithmic/physical engine**:
   - All paper contributions (HCAM, SARA, HED) are stochastic deep neural modules trained end-to-end on top of frozen multi-GB foundation encoders/decoders. Stripping the foundation models to fit `<= 3 GiB` / `<= 120s` offline would either produce a banned synthetic PyTorch `model.fit()` exercise or require discarding the upstream codebase to fabricate an unrelated task.
