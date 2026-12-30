# Provenance & Stage 0 Strong-Fit Gate Record

- **Task ID**: `bme-160-miccai-hwa-unetr-hierarchical-wind`
- **Subdomain**: `T03_MIC` (`Theme 3: Medical Image Computing`)
- **Paper Title**: *HWA-UNETR: Hierarchical Window Aggregate UNETR for 3D Multimodal Gastric Lesion Segmentation*
- **Authors**: Jiaming Liang, Lihuan Dai, Xiaoqi Sheng, Xiangguang Chen, Chun Yao, Guihua Tao, Qibin Leng, Hongmin Cai, Xi Zhong
- **Venue / Year**: MICCAI 2025 (`arXiv:2505.10464v3`, 27 May 2025)
- **Paper URL**: `https://arxiv.org/pdf/2505.10464v3.pdf`
- **Official Repository**: `https://github.com/jeming-creater/hwa-unetr`
- **Pinned Commit SHA**: `b89d4f855186f0b01cac26f9c78d191b758cdbc3`
- **Local Symlinks**:
  - `authoring/bme-160-miccai-hwa-unetr-hierarchical-wind/paper.pdf`
  - `authoring/bme-160-miccai-hwa-unetr-hierarchical-wind/paper.txt`
  - `authoring/bme-160-miccai-hwa-unetr-hierarchical-wind/upstream-repo`

## Paper Sections / Equations ↔ Upstream Repo Files Mapping

| Paper Section / Equation | Mechanism | Upstream Repository File(s) |
|---|---|---|
| Sec. 2 (GCM 2025 Dataset: FS-T2W, CE-T1W, ADC, 500 patients) | Multimodal NIfTI loading, resizing to `128×128×64`, intensity scaling & random flips | `src/loader.py` (`load_MR_dataset_images`, `get_GCM_transforms`, `MultiModalityDataset`, `get_dataloader_GCM`), `config.yml` |
| Sec. 3.1 (4-stage U-shaped Encoder-Decoder, Fig. 2a) | Hierarchical 3D encoder/decoder with `Conv3d` downsampling & `ConvTranspose3d` upsampling | `src/model/HWAUNETR.py` (`Encoder`, `TransposedConvLayer`, `HWAUNETR`) |
| Sec. 3.2, Eq. (1) (Hierarchical Window Aggregate Block, Fig. 2b) | Per-channel `Conv3d(1,1,k=r)` for `k∈{1,2,4,8}`, trilinear upsampling, `Conv3d(4,C,3)`, softmax-weighted channel sum | `src/model/HWAUNETR.py` (`HWABlock`) |
| Sec. 3.3 (Stratified Group Convolution Block, Fig. 2c) | Dual `Conv3d(3)` + pointwise `Conv3d(1)` + `InstanceNorm3d` + GELU/Swish residual block | `src/model/HWAUNETR.py` (`GMPBlock`, `MlpChannel`) |
| Sec. 3.4, Eq. (2) (Tri-orientated Fusion Mamba Block, Fig. 2d) | Forward/reverse/inter-slice Mamba SSM (`bimamba_type="v3"`) + cross-orientation dot-product attention `softmax(q^T k) v` + `Conv3d` fusion | `src/model/HWAUNETR.py` (`MFABlock`), `requirements/mamba_simple.py` (`Mamba.forward` returning `(out, o_1, o_2, o_3)`), vendored third-party `requirements/Mamba/{causal-conv1d,mamba}` |
| Sec. 4.2 (Implementation Details: 300 epochs, AdamW, Dice + Focal Loss, 4× A100 GPUs) | Supervised PyTorch/MONAI/Accelerate training loop & cosine LR scheduler | `train_seg_GCM.py`, `src/optimizer.py` (`LinearWarmupCosineAnnealingLR`), `src/utils.py`, `train.sh` |

## Stage 0 Strong-Fit Gate Decision: `SKIP_NON_FIT`

1. **No non-DL algorithmic/physical BME engine (pure supervised black-box neural network training)**:
   - All 12 `.cu`, 2 `.cpp`, 6 `.h`, and 4 `.cuh` files in the repository are verbatim vendored third-party 2023 snapshots of Tri Dao & Albert Gu's `causal-conv1d` and `mamba-ssm` under `requirements/Mamba/`.
   - Outside those vendored dependencies, the authored codebase is only 5 Python files totaling 1,321 lines (`HWAUNETR.py` 352L, `loader.py` 232L, `optimizer.py` 100L verbatim MONAI, `utils.py` 415L, `train_seg_GCM.py` 222L) plus a 4-line tuple-return patch in `requirements/mamba_simple.py`.
   - The paper contains no physical forward/inverse operator, PDE/FEM solver, registration/reconstruction/topology algorithm, pretrained weights, or sample volumes; its sole method is supervised 300-epoch end-to-end training on 500 clinical GCM 2025 scans (external Google Drive) and 1,251 BraTS 2021 scans (external Synapse).
   - Forcing a task here would either violate BANNED #2 (stochastic Kaggle-style `model.fit()` DL training on synthetic data) or discard the upstream codebase to invent an unrelated puzzle.
2. **Offline ARM64 GB10 / `<= 3 GiB` RAM+VRAM / `<= 120s` incompatibility**:
   - `mamba_ssm`, `causal_conv1d`, `accelerate`, and `easydict` are absent from `bmebench-base-imaging-gpu:arm64`; the vendored 2023 `requirements/Mamba/*/setup.py` hardcode `linux_x86_64` and `sm_70/sm_80/sm_90` (lacking `sm_120/sm_121` for GB10 CUDA 13.0), while the patched `requirements/mamba_simple.py` raises `UnboundLocalError` if `use_fast_path=False` (`o_1, o_2, o_3` unassigned outside CUDA `v3` fast path).
   - At the paper's `config.yml` crop `(128, 128, 64)` (`batch_size=2`, `depths=[2,2,2,2]`), Stage 0 `MFABlock` materializes a dense `(B, 1, L, L)` attention matrix with `L = 32×32×16 = 16,384` (`~1.0 GiB` per sample per layer for scores alone, `> 4 GiB` forward+softmax at `B=2`), exceeding the `<= 2 GiB VRAM / <= 3 GiB total` Spark unified-memory cap and requiring multi-GPU A100 training (300 epochs).
