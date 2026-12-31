# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-274-miccai-global-and-local-contrastiv`

- **Task ID**: `bme-274-miccai-global-and-local-contrastiv`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only 2-core deterministic)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100** (0 defects)

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Grounding Audit (PASS)
- **Publication Year & Source Record**: Verified in `seed_spec.json` and `PROVENANCE.md` — *Global and Local Contrastive Learning for Joint Representations from Cardiac MRI and ECG* (MICCAI 2025 / LNCS 15960, volume year `2026`, arXiv `2506.20683v1` June 2025; `pub_year = 2026` in `(2025, 2026)`).
- **Full-Text Paper on Disk**:
  - `authoring/bme-274-miccai-global-and-local-contrastiv/paper.txt`: exists (`30,215` bytes `>= 14,000` chars).
  - `authoring/bme-274-miccai-global-and-local-contrastiv/paper.pdf`: exists (`1,013,384` bytes, valid PDF 1.5, 11 pages, metadata matches title & authors).
- **PROVENANCE Traceability**: `PROVENANCE.md` maps §3.1, Fig. 1, §3.2 Eqs. (1)–(4), §4, §4.1–4.3, and §5 to exact upstream files under `upstream-repo/ecgcmr/`.
- **Upstream Repo & Critical-Path Source Integration**:
  - `upstream-repo/` exists on disk; `git rev-parse HEAD` verified as `2c1953268918a53e9639a6a35ff378f9082f9d6c`, matching `seed_spec.json` `head_sha` verbatim.
  - `environment/gating.py` (`Interpolate`, `BeatWindows`) directly adapts the upstream sorted R-to-R beat-windowing & linear interpolation operator from `ecgcmr/multimodal/multimodal_utils/form_ed_ed_patches.py` (SHA-256 locked in `tests/b_verify.py` and verified `max_abs_diff = 0.0` against the phantom resampler).
  - `environment/objectives.py` (`GlobalContrastiveLoss`, `LocalContrastiveLossOut`) directly extracts the upstream contrastive loss modules from `ecgcmr/multimodal/multimodal_loss/GlobalMultiModalLoss.py` and `LocalMultiModalLossSoft.py` (SHA-256 locked and invoked directly in float64 by `tests/b_verify.py` to grade `pat` and `ph` losses).
  - `environment/form_ed_ed_patches.py` (`ECGHeartBeatRepresentation`) and `environment/EmbeddingsReduction.py` (`EmbeddingsReduction`) preserve the upstream multimodal module interfaces on the critical execution path (`standalone_bypass = 0.0`, plus `anti_bypass_forward_equivalence` check in `tests/b_worker.py`).

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Audited all files under `tasks/bme-274-miccai-global-and-local-contrastiv/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **Zero** leaks of paper title, author names, venue (`MICCAI`), DOI, arXiv/bioRxiv ID, `alsalivan`, `ecgcmr`, UK Biobank, or GitHub/GitLab URLs.
  - **Zero** leaks of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T11_BHI"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, no `[verifier.environment]` block.

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit (PASS)
- **Authentic Biomedical Engineering Computation**: Genuine multimodal cardiac electrophysiology + short-axis cine mechanics pipeline. Subjects have coupled 7-factor electro-mechanical phenotypes (chamber size, ED ellipticity, global FAC, systolic timing/relaxation, 2D regional hypokinesia + tardokinesia) with exact Einthoven/Goldberger 12-lead potentials, physiological Bazett T-wave timing, QRS width/S-trough scaling, 50/60 Hz mains interference, curving respiratory wander, broadband EMG, aberrant PVCs/motion bursts, persistent poor-contact leads, 3D site rotations, chest attenuation, and bank-to-query phenotype shifts across 6 clinical/acquisition regimes (12 sites, `N = Q = 512` per site). Not a stdin/stdout JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Dockerfile & Offline Determinism**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, enforces 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""`), and executes 100% offline deterministically (`torch.use_deterministic_algorithms(True)`).
- **Resource Headroom**: Combined peak RSS `2166.22 MiB <= 3072 MiB` (3 GiB budget); inner verify time `31.235 s` (`600 s` verifier timeout = `19.2x` oracle verify time).

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit (PASS)
- **No Closed-Form Leakage / No Shortcut**: `CONTRACT.md` specifies interfaces, coordinate/sampling conventions, physical bounds, scoring formulas, and SLA bounds cleanly without leaking algorithmic recipes.
- **Solution Integrity**: `solution/solve.sh` only copies `form_ed_ed_patches.py` and `EmbeddingsReduction.py` into `/workspace`; no `/tests/` access, no stdout emission, deterministic (`0.0` diff across repeats and cross-site statelessness probe).
- **Independent Wrong-Control Receipts** (verified on disk in `authoring/.../b-controls/out_final_5/`):
  - `control1_nop`: `reward = 0.0` (`10/50` passed; raises `NotImplementedError`).
  - `control2_standalone_bypass`: `reward = 0.0` (`26/50` passed; fails all 6 regimes and 12/12 SLAs).
  - `control3_naive_mean_ridge`: `reward = 0.0` (`26/50` passed; fails all 6 regimes and 12/12 SLAs).
  - `control4_strong_competent` (beat median + linear detrend + smoothing + PCA-64 + GCV Ridge + bounds): `reward = 0.0` (`28/50` passed; fails all 6 hidden regimes and 10/12 SLAs across `E, F, H, V, pat`).
  - `control5_amp_norm_krr` (8-lead physical-time 50/60 Hz notch + beat median + QRS-span norm + RBF+Linear KRR + bounds): `reward = 0.0` (`49/50` passed; fails `V_mean = 0.0925 > 0.091`).

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)
Inspected native Harbor 0.28.0 trial outputs under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (all task file timestamps strictly precede the trial start times, and both trials share identical `task_checksum = 12dafbf74a94601aebb0e6f244fbd5cdd67a360843ac9bac5cd590e0505fb8af`):
- **`oracle` (`bme-274-miccai-global-and-local__rC7fVgp`)**:
  - `verifier/reward.txt = 1.0`, `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: `50 / 50` checks passed across all 10 families, all 12 sites scored in float64, `total_verify_sec = 31.235 s`, `combined_peak_rss_mib = 2166.22 MiB`.
  - Oracle headroom across all 12 continuous SLA bounds: `+16.31%` (`E_max`) to `+31.45%` (`pat_max`) — every bound exceeds `>= 15%` fair headroom.
- **`nop` (`bme-274-miccai-global-and-local__puuC8Lr`)**:
  - `verifier/reward.txt = 0.0`, `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: `10 / 50` passed (`40 / 50` failed cleanly on `NotImplementedError`).

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)
1. **Float64 Descriptors & Cross-Modal Loss Equations (`tests/b_verify.py:compute_descriptors`, `score_batch_float64` vs `CONTRACT.md` §Scoring)**:
   - Verified `E = R[0,s]`, `A[k] = pi * mean_s(R[k,s]^2)`, `F = 100*(1 - min_k A[k]/A[0])`, `D[k,s] = E[s] - R[k,s]`, `m[k] = mean_s D[k,s]`, `H[k,s] = D[k,s] - m[k]`, `V[k,s] = R[(k+1)%13, s] - R[k,s]` (`torch.roll(X, -1, dims=1) - X`), and `v[k] = mean_s V[k,s]`.
   - Verified subject vector `u` (`[(mean_s E - 24)/3, (F - 52)/10, (m[4]-m[7]-0.9)/2, mean_k H/0.65, 2.0]`) and phase vector `p` (`[(m - 3)/4, v/2, H/3, 1.0]`), evaluated in float64 with `GlobalContrastiveLoss(temperature=0.04, alpha=0.5)` and `LocalContrastiveLossOut(T=13, temperature=0.025, std=0.0, alpha=0.5)`. Matches `CONTRACT.md` exactly.
2. **Physical & Geometric Bounds (`tests/b_verify.py:check_physical_bounds` vs `CONTRACT.md` §Physical and execution requirements)**:
   - Verified CPU `float32`/`float64`, exact `[Q, 13, 8]` shape, finiteness, `[4, 40]` mm bounds, `R[k,s] <= R[0,s]`, cyclic phase jump `<= 10` mm (mod 13), cyclic sector jump `<= 10` mm (mod 8). Matches `CONTRACT.md` exactly.
3. **12-Bound Binary Decision & Per-Site Max Checks (`tests/b_verify.py:SLA_BOUNDS` vs `CONTRACT.md` §Binary decision)**:
   - All 6 Mean (`0.60, 2.09, 0.208, 0.091, 2.66, 0.54`) and 6 Maximum (`0.66, 2.54, 0.253, 0.106, 3.22, 0.612`) inclusive bounds match `CONTRACT.md` verbatim. The per-site `site_XX_sla_max_bounds` check is mathematically equivalent to `max_s m_s[k] <= lim_max[k]` and introduces zero unannounced constraints.
4. **Anti-Bypass MRI Token Interface (`tests/b_worker.py` vs `CONTRACT.md` §Interfaces)**:
   - `p_cine = torch.diag_embed(8.0 * p_target)` passed through `_transform_mri_embeddings` recovers `p_target` identically, confirming `EmbeddingsReduction.forward` matches the two-stage `ECGHeartBeatRepresentation.forward -> EmbeddingsReduction.project` path (`max_diff = 0.0`).
