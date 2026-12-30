# Provenance — `bme-161-iclr-se-diff-simulator-and-experie`

> **PRIVATE AUTHORING FILE — NEVER COPY INTO `tasks/`!**

## Source Paper
- **Title**: SE-Diff: Simulator and Experience Enhanced Diffusion Model for Comprehensive ECG Generation
- **Authors**: Xiaoda Wang, Kaiqiao Han, Yuhao Xu, Xiao Luo, Yizhou Sun, Wei Wang, Carl Yang
- **Venue**: ICLR 2026 (The Fourteenth International Conference on Learning Representations)
- **Year**: 2026
- **arXiv / Paper URL**: `https://arxiv.org/pdf/2511.09895v2.pdf` (`arXiv:2511.09895v2`)
- **DOI**: N/A (ICLR 2026 conference paper)

## Official Upstream Repository
- **Repo URL**: `https://github.com/ignite-abd/se-diff`
- **Pinned Commit SHA**: `dd0a476d490a1ae3dbfd346e9ce57820014ff907`
- **Local Prefetched Dir**: `/data/shared/benchmarks/bme-bench/prefetched/bme26-iclr-se-diff-simulator-and-experience-enh-62b088/upstream-repo`

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping

| Paper Section / Equation / Algorithm | Mathematical / Physical Mechanism | Upstream Repo File(s) | Task Integration & Real-System Extensions |
|---|---|---|---|
| **Sec. 2.1 (Eq. 1–3) & Sec. 3.5 (Eq. 24–25)** | DDPM forward noising, linear variance schedule $\{\beta_t\}$, Tweedie clean-latent estimate $\hat{z}_0(z_t, t, c)$, reverse posterior sampling | `generate.py` (`generation_from_net`, `build_scheduler`), `train.py` | Offline self-contained DDPM scheduler (no `diffusers` dependency) + physics-guided reverse posterior sampling through `ECGconditional`, `VAE_Decoder`, and `MiniDecoderMSE` on NVIDIA GB10 GPU |
| **Sec. 2.2 (Eq. 4–10)** | McSharry 3-ODE cardiac oscillator $(x,y,z)$ on unit limit cycle with $\{P,Q,R,S,T\}$ Gaussian phase deflections, angular velocity $\omega$, baseline $z_0(t)$, explicit Euler integration | Referenced by `utils/simulator_trainer.py` (missing ODE engine in upstream) | Implemented full sub-stepped explicit Euler 12-lead dynamical ECG simulator in `utils/ecg_simulator.py` and wired directly into `utils/simulator_trainer.py` & `generate.py` |
| **Appendix B (Eq. 27–33)** | Trend-aware affine-trend projection $\hat{y}(t) = c + s z_\eta(t) + b(t-\bar{t})$, scale/width/amplitude regularizers ($w_T=2$), cyclic phase-ordering hinge $L_{\text{ord}}$ ($m=0.05\text{ rad}$), polarity canonicalization | Referenced by Sec. 3.3 & `utils/simulator_trainer.py` (not implemented in upstream) | Required core calibration subsystem in `utils/ecg_simulator.py` for both offline class-prior fitting (from reference corpus) and test-time corrupted/drifted/swapped 12-lead patient calibration |
| **Sec. 3.1 (Eq. 11–16)** | 1D Convolutional/Attention VAE (`VAE_Encoder`, `VAE_Decoder`) + Beat Decoder (`MiniDecoderMSE`) + multi-beat one-sided log-magnitude rFFT spectral consistency $L_{\text{spec}}$ | `vae/vae_model.py` (`SelfAttention`, `VAE_AttentionBlock`, `VAE_ResidualBlock`, `VAE_Encoder`, `VAE_Decoder`, `MiniDecoderMSE`, `loss_function`) | Vendored cleaned `vae/vae_model.py` with compact channel width (`base_channels=32`, `base=64`, `target_len=165`, `latent_len=256`); pretrained weights shipped in `prerequisites/vae_bundle.pt`; $L_{\text{spec}}$ implemented in `utils/simulator_trainer.py` |
| **Sec. 3.2 (Eq. 17) & Appendix E** | Conditional 1D U-Net denoiser (`ECGconditional`) with `TimeEmbedding`, `SelfAttention`, `CrossAttention` fusing text + `(sex, age, heart rate)` metadata | `unet/conditional_unet.py` (`TimeEmbedding`, `SelfAttention`, `CrossAttention`, `Block`, `DownsamplingBlock`, `UpsamplingBlock`, `BottleneckNet`, `ECGconditional`) | Vendored cleaned `unet/conditional_unet.py` preserving the upstream condition-dict key-ordering defect (`gender` vs `sex`) that the solver must fix; pretrained base U-Net weights shipped in `prerequisites/diffusion_unet.pt` |
| **Sec. 3.3 (Eq. 18–20)** | Simulator-guided Euler ODE residual $L_{\text{Euler}}$ and Einthoven's triangle + Goldberger's central terminal frontal-plane derivative constraint $L_{\text{inter-lead}}$ | `utils/simulator_trainer.py` (`simplify_label`, `extract_first_cycle`, `LEAD_IDX`, `interlead_constraint_loss`, `get_simulator_loss`) | Vendored cleaned `utils/simulator_trainer.py` (with upstream static finite-difference shortcut bug to repair into true state-dependent ODE RHS $f_z(x_\ell, y_\ell, h_\ell, t_\ell; \eta)$ & coupled frontal-plane derivative residual) |
| **Sec. 3.4 (Eq. 21–22) & Appendix C/J** | Tri-view EHR Jaccard retrieval $\tau(u, u') = \lambda_1 J_{\text{Diag}} + \lambda_2 J_{\text{Med}} + \lambda_3 J_{\text{Proc}}$, top-$k$ consensus, strict patient-level split (`subject_id` exclusion) | `utils/text_embeddings.py` (upstream OpenAI API wrapper replaced with offline deterministic clinical encoder) | Offline synthetic de-identified EHR cohort (`prerequisites/ehr_cohort.json`) + `utils/experience_rag.py` + `utils/text_embeddings.py` resolving vague/incomplete diagnoses and stale HR metadata |
| **Sec. 4.1 (Table 1–2, Eq. 26)** | Signal-level stability (MAE, NRMSE, Pearson $r$), feature-level physiology ($\text{MAE}_{\text{HR}}$), diagnostic alignment (`rCLIP`), beat-level morphology & clinical intervals (PR, QRSd, QT, QTcF, ST@J+60) | `evaluation_metrics.py`, `evaluate.py` | Public schema/basic waveform sanity checker in `evaluate.py`/`evaluation_metrics.py`; full dual-lock clinical & physical grading suite (including held-out clinical ECG encoder for `rCLIP`) in hidden `tests/` |

## Upstream Files Vendored & Anonymized into `tasks/<id>/environment/`
- `vae/vae_model.py` (cleaned from `upstream-repo/vae/vae_model.py`, parameterized `base_channels`/`latent_len`)
- `unet/conditional_unet.py` (cleaned from `upstream-repo/unet/conditional_unet.py`)
- `utils/simulator_trainer.py` (cleaned from `upstream-repo/utils/simulator_trainer.py`)
- `utils/path_utils.py` (cleaned from `upstream-repo/utils/path_utils.py`)
- `utils/text_embeddings.py` (adapted from `upstream-repo/utils/text_embeddings.py` to offline deterministic clinical encoder)
- `utils/ecg_plot.py` (cleaned from `upstream-repo/utils/ecg_plot.py`)
- `dataset/ecg_latent_dataset.py` (cleaned from `upstream-repo/dataset/ecg_latent_dataset.py`)
- `generate.py` (adapted from `upstream-repo/generate.py`)
- `evaluation_metrics.py` (cleaned from `upstream-repo/evaluation_metrics.py`)
- `evaluate.py` (adapted from `upstream-repo/evaluate.py`)
- All paper titles, author names, venue names, arXiv IDs, DOIs, and GitHub URLs stripped from every agent-visible file.
