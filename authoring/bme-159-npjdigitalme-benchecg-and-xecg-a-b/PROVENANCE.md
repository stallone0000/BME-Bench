# Provenance & Stage 0 Strong-Fit Audit (Private — Authoring Only)

## Paper Citation
- **Title**: BenchECG and xECG: a benchmark and baseline for ECG foundation models
- **Authors**: Riccardo Lunelli, Angus Nicolson, Samuel Martin Pröll, Sebastian Johannes Reinstadler, Axel Bauer, Clemens Dlaska
- **Venue**: *npj Digital Medicine* (arXiv:2509.10151v1)
- **Publication Year**: 2026
- **DOI**: `10.1038/s41746-026-03196-y`
- **Paper URL**: `https://arxiv.org/pdf/2509.10151.pdf`
- **Official Upstream Repository**: `https://github.com/dlaskalab/bench-xecg`
- **Pinned Commit SHA**: `38cebe17e6b250d3ea8127d2bf57cf61b37c87ec`
- **Subdomain / Stack**: `T01_BSP` (`neuro-signal`, CPU-only `bmebench-base-neuro-signal:arm64`)

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping
- **BenchECG Benchmark Suite (Methods: BenchECG datasets & tasks, Table 1, BenchECG score)**:
  - Dataset loaders for 8 external multi-GB clinical datasets (PTB-XL, CPSC2018, MIT-BIH, Apnea-ECG, DeepBeat PPG, Exercise-ECG, PhysioNet-credentialed MIMIC-IV-ECG, CODE-15% + restricted CODE): `bench_xecg/dataset/{ptb_xl,cpsc2018,mit_bih,sleep_apnea,deepbeat,intense_exercise,mimic_iv,code_dataset,chapman,incart,heedb,pretraining_dataset,dataset_preparation_utils,generic_utils}.py`, `prepare_dataset.py`
  - Downstream PyTorch Lightning trainers & metrics (Eq. 1 Cox PH loss, Eq. 2 SMAPE/RSMAPE, 20 ms / 150 ms R-peak matching, minute-level apnea AUROC, C-index): `bench_xecg/trainers/{common_trainer,ptb_xl_trainer,cpsc_2018_trainer,mit_bih_trainer,r_peaks_trainer,sleep_apnea_trainer,deepbeat_trainer,mimic_lab_trainer,regression_trainer,survival_trainer}.py`
  - Experiment runner & CSV score aggregation: `train_all.py`, `run_scripts/train_*.py`, `benchscore.py`
- **xECG Architecture (Methods: xECG Architecture, Fig. 1b)**:
  - Thin PyTorch wrapper around external third-party `xlstm.xLSTMBlockStack` (`s,s,m,m,s,s,m,m,s` alternating forward/reverse sequence flipping) + `nn.Conv1d` linear patch embedding + pooling/linear heads: `xecg/xECG.py`, `xecg/downstream_models.py`, `bench_xecg/models/{xlstm_model,classification,modules,pooling,utils}.py`
  - Pretrained weights hosted externally on HuggingFace (`riccardolunelli/xECG_base_model_v1`).
- **SimDINOv2 Self-Supervised Pretraining (Methods: Self-supervised pretraining, Eqs. 3–14, Fig. 1c)**:
  - EMA teacher-student loop (Eqs. 3–4), patch MSE/cosine loss (Eqs. 5–6), multi-view compression loss (Eqs. 7–8), coding-rate regularization (Eqs. 9–11), composite loss (Eq. 12): `bench_xecg/trainers/ssl_pretrainer.py`, `bench_xecg/utils/loss_utils.py` (`SimDINOv2Loss`), `pretrain.py`
  - ECG augmentations (lead dropout, FFT low-pass 0.5 Hz baseline swap, multiplicative Gaussian jitter Eq. 13, random amplitude scaling Eq. 14): `bench_xecg/augmentations.py`
- **Vendored Baseline Foundation Models (Methods: Model selection)**:
  - `bench_xecg/models/{st_mem,ecg_jepa,ecg_founder,cpc,transformer}/` — third-party model architectures loading external pretrained checkpoints (`./pretrained_models/{st_mem,ecg_jepa,ecg_founder,ecg_cpc}/...`). Note that the only C++/CUDA files (`bench_xecg/models/cpc/extensions/cauchy/*`) are verbatim third-party S4 Cauchy kernels copied for an un-evaluated ablation baseline (`ecgcpc`), not part of xECG.

## Stage 0 Strong-Fit Gate Decision: `SKIP_NON_FIT`
1. **Requires multi-GB external foundation checkpoints, credentialed/restricted clinical datasets, and multi-GPU H100/L40S training**:
   - Pretraining `xECG` (57M params) requires ~8M ECGs (restricted CODE + Chapman/Ningbo + INCART) trained for 100 epochs on H100/H200 GPUs using `xlstm` CUDA/Triton kernels.
   - Running `BenchECG` requires downloading external pretrained foundation checkpoints (`xECG` 57M, `ST-MEM` 85.2M, `ECG-JEPA` 85.4M, `ECGFounder` 30.7M) and 8 clinical datasets (1.67M recordings including PhysioNet-credentialed MIMIC-IV-ECG), requiring 5.1–26.1 L40S GPU-hours.
2. **No self-contained deterministic BME signal-processing/physical engine in the repository**:
   - Paper explicitly omits signal preprocessing (*"We intentionally omit any other kind of pre-processing steps, e.g., normalisation or extensive filtering"*).
   - `xECG` delegates all recurrent sequence modeling to the third-party `xlstm` package (absent from `bmebench-base-neuro-signal:arm64`, along with `lightning`, `torchmetrics`, and `lifelines`).
3. **Force-fitting violates Stage 0 & Stage 1 Iron Laws**:
   - Running offline on CPU within `<= 3 GiB` RAM and `<= 120s` would require either a stochastic toy PyTorch `model.fit()` exercise on synthetic waveforms (banned by Stage 1 BANNED #2 and Stage 0) or discarding the paper's foundation-model SSL/benchmarking mechanism to fabricate an unrelated classical ECG task around thin metric/augmentation helpers.
