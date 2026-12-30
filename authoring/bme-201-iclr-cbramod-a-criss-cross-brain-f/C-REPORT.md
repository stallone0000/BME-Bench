# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-201-iclr-cbramod-a-criss-cross-brain-f` (Round 1)

**Verdict**: `ready_for_luna`  
**Audit Score**: **97 / 100**  
**Real Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)
- **Paper Metadata (`seed_spec.json`)**: *CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding*, ICLR 2025 (`pub_year = 2025`, `arXiv:2412.07236v6`).
- **Local Artifacts**:
  - `paper.pdf`: Valid PDF 1.7 document, 37 pages (`pdfinfo` verified, unencrypted, exact title/authors).
  - `paper.txt`: Present on disk, **138,221 chars** (exceeds `>= 14,000` char requirement).
  - `upstream-repo/`: Present on disk at exact verified git commit `b9e961003214326972c567eff390e75b0287e32a` (`https://github.com/wjq-learning/cbramod`), matching `seed_spec.json` and `PROVENANCE.md`.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete table mapping paper §2 Fig. 2, Eq. (1)–(12), §3 Fig. 4–5, §3.1–3.3, and Appendices B–E to exact upstream files (`models/cbramod.py`, `models/criss_cross_transformer.py`, `utils/util.py`, `pretrain_trainer.py`, `preprocessing/preprocessing_tueg_for_pretraining.py`).
- **Substantive Code Integration on Critical Path**: Direct line-by-line comparison confirmed `environment/instrument.py` (`PatchEmbedding` + `ArrayModel`) and `environment/stripes.py` (`TransformerEncoderLayer` + `TransformerEncoder`) integrate the core upstream operators (3-layer `Conv2d` + `GroupNorm(5, 25)` + `GELU` temporal stem, forward-normalized 101-bin `rfft` magnitude spectral branch, `(19, 7)` depthwise conv positional encoding, and half-channel parallel spatial `self_attn_s` / temporal `self_attn_t` attention blocks). Role B's live weight-perturbation test (`upstream_weight_perturbation_sensitivity`) confirms `standalone-bypass == 0.0` (7/92).

## 2. Day-1 Anonymity, Hygiene & Zero Provenance Leak Audit (PASS)
- **Agent-Visible Provenance Scan** (`instruction.md`, `environment/**`, `task.toml`): `grep` across paper title, authors, venue (`ICLR`), `CBraMod`, `criss-cross`, `2412.07236`, arXiv/bioRxiv/DOI/GitHub/GitLab URLs, and dataset names (`TUEG`, `CHB-MIT`, `ISRUC`) returned **0 matches**.
- **Full Task Directory Infrastructure Leak Scan** (`tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f/`): `grep` for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) returned **0 matches**.
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **License Preservation**: Unmodified upstream MIT notice preserved outside the agent workspace in `tests/NOTICE`.
- **Public Handoff Checksums**: All 8 SHA-256 digests in `PUBLIC-HANDOFF.md` match the files in `tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f/` byte-for-byte, and the protected prefix SHA-256 constants in `tests/b_grader.py` match `environment/bench.py`, `environment/stripes.py`, and `environment/instrument.py` byte-for-byte.

## 3. Real-BME-Systems Authenticity & Resource Gate (PASS)
- **Authentic BME Computation**: Differentiating through a frozen multi-channel EEG foundation-model encoder to build voltage-space sensitivity charts coupled to a causal 5-trigger differential EEG head-phantom inverse problem featuring 3D spherical dipole leadfields, common-average referencing (`P_car`), bilinear spatial contact-impedance loading (`D_e(z) = z + P_car(h_e ⊙ z)`), decaying ocular/muscle relaxation state (`V_e = ρ_e V_{e-1} + U_e`), ill-conditioned correlated line noise (`cond(Σ_e) <= 236`), and whole-line telemetry faults. Not an offline JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Container & Offline Determinism**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins BLAS/OMP/Torch threads to 2 (grader enforces `torch.set_num_threads(1)`), runs 100% offline with `0.00e+00` full-session replay determinism error, and peaks at **1332.49 MiB** RSS (`43.4%` of the 3072 MiB limit).

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **Non-Triviality & No Recipe Leakage**: `CONTRACT.md` defines the forward physics, interfaces, coordinates, hard invariants, prefix Cramér–Rao normalization, and acceptance bounds cleanly without leaking algorithmic recipes (no mention of subspace projection, variable projection, Schur-complement Gauss–Newton, or leverage-adjusted fault screening). The problem is a coupled non-convex rank-1 / bilinear / state-space / outlier-rejection inverse problem and is neither self-fuzzable nor self-certifiable convex KKT.
- **Oracle Cleanliness**: `solution/solve.sh`, `solution/stripes.inc`, `solution/instrument.inc`, and `solution/inverse.py` contain zero references to `/tests/`, `/logs/`, or hidden harness state.
- **Oracle Headroom**: All 5 global 50-trigger mean ratios (`1.00030–1.00187` vs limit `1.22`) have **17.88%–18.01%** headroom; worst per-regime 10-trigger max ratios (`1.01589–1.02753` vs limit `1.255`) have **18.13%–19.05%** headroom — well above the `>= 15%` fair-headroom threshold with zero flaky microbenchmarks.
- **Discrimination Controls (Verified on Disk under `b-controls/r1/`)**:
  - `blind_ref` (independent Role B solver): `1.0` (92/92)
  - `nop`: `0.0` (5/89, fails all 5 regimes)
  - `bypass`: `0.0` (7/92, fails anti-bypass & all 5 regimes)
  - `decoupled`: `0.0` (22/92, fails all 5 regimes, global means `229.5–586.4`)
  - `strong_seq` (competent sequential GLS + contact ALS + RLS `W` + plug-in `Vhat_{e-1}`): `0.0` (28/92, fails all 5 regimes, global means `2.38–4.04`)
  - `archived_r0_winner` (Round-0 winning strategy): `0.0` (22/92, fails all 5 regimes, global means `140.8–231.7`)
  - `archived_short_memory`: `0.0` (42/92, fails all 5 regimes, global means `12.37–14.70`)
  - `archived_strong_competent_baseline` (full joint prefix tracker ignoring off-diagonal `Σ_e`): `0.0` (68/92, fails 4 of 5 regimes)

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)
Verified Role B's actual Harbor 0.28.0 artifacts (no task file was modified after `2026-12-30T09:19:12Z`; both runs share identical `task_checksum = 1a4b5996cabc5b6e17098f3cb7a32001e4ed8f6ae9a359e2c287827d2fe02c69`):
- **Oracle** (`bme-201-iclr-cbramod-a-criss-cross-brain-f-oracle/bme-201-iclr-cbramod-a-criss-cro__DGDnt8L`):
  - `verifier/reward.txt == 1.0`, `result.json`: `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: **92 / 92 passed** across all 8 families (`elapsed_sec = 64.31 s` — `9.3×` margin on 600 s timeout, `peak_rss_mib = 1332.49 MiB`).
- **NOP** (`bme-201-iclr-cbramod-a-criss-cross-brain-f-nop/bme-201-iclr-cbramod-a-criss-cro__XWuHdR8`):
  - `verifier/reward.txt == 0.0`, `result.json`: `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: **5 / 89 passed** (`all_passed: false`, `elapsed_sec = 27.65 s`).

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Prefix CRLB Schur-Complement Derivation (`tests/b_crlb.py`)**: Independently verified the adjoint `D_j^*(g) = g + h_j ⊙ P_car(g)`, the `δβ_j` tangent action on full `Z_j = B X_j + O U_j + TAIL V_{j-1}`, the multi-step state recurrence weights (`gamma *= rhos[r]` producing `1, rho_{j-1}, rho_{j-1} rho_{j-2}, ...`), and the exact block-arrow Schur complement (`K * C_A (R_A^T R_A)^{-1} C_A^T + sum_k N_k S_glob^{-1} N_k^T`) with consistent reshape/transpose axis ordering. Exact match to `CONTRACT.md`.
2. **Zero-Spectrum & Masked-Only Calibration Edge Case (`tests/b_grader.py`)**: Verified `C=12, P=3, M=24, D=30` standalone call without `model.frame`, explicit zeroed unmasked patch `pilot[0, 3, 1, :] = 0.0` (matching zero magnitude derivative at zero spectrum), masked-only basis zero-transfer check (`<= 3e-5`), and `M=1` nominal-transfer invariance under non-empty contact modes. Exact match to `CONTRACT.md`.
3. **Hard Checks 1–3 & Regime Parameter Bounds (`tests/b_suite.py`, `tests/b_grader.py`)**: Verified all 10 `SESSION_SPECS` strictly satisfy every contract dimension and bound (`C ∈ [14,18]`, `P ∈ [4,5]`, `K=768`, `G ∈ [112,156]`, `H ∈ [5,8]`, `S ∈ [14,21]`, `R ∈ [4,7]`, `M_0 ∈ [56,68]`, `M_{e>0} ∈ [31,38]`, `S+H+R < M`, `L_e ∈ [5,8]`, `a_e ∈ [0.64,1.18]`, `ρ_e ∈ [0.72,0.93]`, `max |h_e| <= 0.32`, `cond(Σ_e) <= 241`), and verified exact implementation of Hard Check 1 (support, `sv[1]/sv[0] <= 1e-6`, `|X| <= 25`, `|U| <= 40`), Hard Check 2 (nominal missing `|B Xhat| <= 100 µV`), and Hard Check 3 (residual with true `D_e, V_{e-1}, T_e` and deterministic tie-break `(-norm, index)`).

## 7. Final Recommendation
Approve **`ready_for_luna`** immediately.
