# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-198-miccai-2-tokenizer-differentiable`

- **Task ID**: `bme-198-miccai-2-tokenizer-differentiable` (`T11_BHI`, `neuro-signal`)
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (Iron Law)
- **`seed_spec.json`**: Verified `pub_year = 2025`, MICCAI 2025, `paper_url = https://arxiv.org/pdf/2507.00316v2.pdf`, `repo_url = https://github.com/siyou-li/u2tokenizer`, `head_sha = 7c9c4d93727eb872e14c678c7d3fb7d043ee7283`.
- **`paper.pdf` & `paper.txt`**:
  - `authoring/bme-198-miccai-2-tokenizer-differentiable/paper.pdf`: Exists (symlink to prefetched copy), valid PDF 1.5, **15 pages**, 3,036,358 bytes (`pdfinfo` verified).
  - `authoring/bme-198-miccai-2-tokenizer-differentiable/paper.txt`: Exists (symlink to prefetched copy), **36,146 bytes** (`>= 14,000` requirement).
- **`PROVENANCE.md`**: Maps concrete paper sections/figures/equations (§1, §2.1 Fig. 1, §2.2 Fig. 2, §2.2 p. 5 soft token selection & multi-scale pooling, §2.2 visual/text cross-attention, §2.3/§2.4/§3 scope boundary) directly to exact upstream repository source files (`src/model/u2tokenizer/rma.py`, `svr.py`, `tta.py`, `u2Tokenizer.py`, etc.).
- **`upstream-repo/`**: Exists with exact `git rev-parse HEAD == 7c9c4d93727eb872e14c678c7d3fb7d043ee7283`.
- **Substantive Source Integration on Critical Path**:
  - `environment/codec/rma.py` is byte-for-byte identical to upstream `src/model/u2tokenizer/rma.py` (`diff` = 0 lines).
  - `environment/codec/svr.py` directly incorporates upstream `SpatioTemporalAttentionLayer`, `SpatioTemporalSignificanceScoring`, `DifferentiableTokenSelection`, and `DynamicMultiScalePooling` (extended cleanly for scan-specific score fields and prescribed scale gates).
  - `environment/codec/tta.py` directly incorporates upstream `MultiHeadCrossAttention` (extended with `log_mass`).
  - `environment/codec/reader.py` executes all upstream operators on the critical path; `tests/verify_suite.py` enforces exact SHA-256 hashes on frozen files and extension-point prefixes; Role B proved `ctrl2_standalone_bypass == 0.0`.

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/**`):
  - Full case-insensitive scan for paper title, authors (`Siyou Li`, `Pengyao Qin`, `Huanan Wu`, `Dong Nie`, `Arun J. Thirunavukarasu`, `Juntao Yu`, `Le Zhang`), venue (`MICCAI`), arXiv ID (`2507.00316`), repo name (`u2tokenizer`), GitHub/GitLab/DOI URLs, and dataset names (`CT-Rate`, `AMOS-MM`, `AbdomenAtlas`) returned **zero leaks** (one regex substring hit on `dpo` inside `"midpoint"` in `CONTRACT.md:11` confirmed benign).
  - `tests/NOTICE` (MIT license attribution) is properly placed inside `tests/` outside the agent view.
- **Entire task directory** (`tasks/bme-198-miccai-2-tokenizer-differentiable/**`):
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

## 3. Real-BME-Systems Authenticity & Runtime Compliance
- **Authentic BME Computation**: Executes genuine 3D volumetric CT multi-window Hounsfield-unit encoding (lung `-550/900`, soft tissue `50/340`, bone `400/1400`, narrow liver `100/140` HU), 4x4 non-overlapping spatial patching, slice-spacing-calibrated spatio-temporal relative multi-head attention (`RelativeMultiheadAttention`), 24-slot soft token selection with dyadic `1x/2x/4x` multi-scale pooling, and second-order differentiable clinical query readout (`log Z`, normalized 8-channel readout `y`, and 8x4 query sensitivity Jacobian `dy/dq`) across 6 clinical CT phantom regimes (thoracic nodules, multiphase abdomen, cranial hemorrhage, thin-slice vascular CTA, coarse thoracoabdominal drift, and low-SNR metal streak artifacts).
- **Dockerfile & Offline Determinism**: Uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), requires zero network access, and runs deterministically on CPU (`0` VRAM, peak RSS `568.72 MiB <= 3072 MiB` budget).

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit
- **No Algorithm Leakage**: `CONTRACT.md` specifies exact mathematical definitions, bounds, fixed operators, and quality limits without leaking the active-set simplex-face L-BFGS-B + dyadic pairing algorithm or the closed-form centered covariance formula for `j`.
- **100% Fairness & Headroom**: Every hidden assertion (shapes, `float64` dense CPU strided tensors, `field in [-60, 60]`, `masses in [-20, 20]`, input immutability, stateless determinism, `<= 2` threads, `<= 3072 MiB` RSS, independent-gate 2nd-order autograd at `atol=2e-9, rtol=2e-8`, and all 8 unrounded inclusive SLA limits across 12 scans) is explicitly specified in `instruction.md` + `CONTRACT.md`.
  - Oracle headroom across all 8 continuous metrics is **`+16.1%` to `+35.0%`** (all `>= 15%`), with zero host-load microbenchmarks (`30.955s` vs `600s` timeout = `19.4x` margin).
- **Strong Baseline Discrimination** (verified in `b-controls/controls_summary.json` & `b-controls/run_controls.py`):
  - `ctrl1_nop`: `8/38`, reward `0.0`
  - `ctrl2_standalone_bypass`: `17/38`, reward `0.0`
  - `ctrl3_decoupled_kmeans_mass`: `18/38`, reward `0.0`
  - `ctrl4_strong_zy_only`: `20/38`, reward `0.0`
  - `ctrl5_strong_fine_only`: `18/38`, reward `0.0`
  - `ctrl6_renorm_prior_bug`: `14/38`, reward `0.0`
  - `ctrl7_strong_2stage_lbfgs` (bug-free competent 2-stage L-BFGS baseline jointly optimizing `(field, masses)` on `(z, y, j)` with true `gates` and exact `tta.response` passing 8/8 autograd checks): `22/38`, reward `0.0`, failing across all 6 clinical regimes on `loc`/`att`/`j` pooled & worst limits.
- **Oracle Integrity**: `solution/solve.sh`, `solution/compressor.py`, and `solution/response.py` operate strictly on `/workspace/codec/`, do not inspect `/tests/`, preserve frozen prefixes verbatim, and are stateless and deterministic (`max_diff = 0.0`).

## 5. Verified Role B Harbor 0.28.0 Receipts (No Redundant Re-Run)
- **Timestamps**: All files under `tasks/bme-198-miccai-2-tokenizer-differentiable/` were last modified at or before `2026-12-30 16:05:02 +08`, strictly prior to the Harbor oracle (`08:05:11Z` / `16:05:11 +08`) and nop (`08:06:10Z` / `16:06:10 +08`) runs.
- **Oracle Receipt** (`synth/b-verify-jobs/bme-198-miccai-2-tokenizer-differentiable-oracle/bme-198-miccai-2-tokenizer-diffe__e4gktPg/`):
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `verifier_result.rewards.reward == 1.0`, `reward_valid == true`, `exception_info == null`
  - `verifier/results.json`: **`38/38` PASS** across all 10 families, `elapsed_sec = 30.955s`, `peak_rss_mib = 568.72 MiB`.
- **Nop Receipt** (`synth/b-verify-jobs/bme-198-miccai-2-tokenizer-differentiable-nop/bme-198-miccai-2-tokenizer-diffe__BmZGRe5/`):
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `verifier_result.rewards.reward == 0.0`, `reward_valid == true`, `exception_info == null`
  - `verifier/results.json`: **`8/38` PASS / `30/38` FAIL**, `elapsed_sec = 0.194s`.

## 6. Ground-Truth Spot-Checks Against `CONTRACT.md`
1. **Independent-gate differentiation (`verify_suite.py:421–430`)**: Tests unnormalized positive `g_unnorm = sc["gates"] * [1.7, 0.8, 1.3]` against independent `torch.autograd.grad(..., create_graph=True)` of `ref_read`. Directly faithful to `CONTRACT.md` ("Gates vary as independent entries for this check, with no renormalization" and `reader.read` formula), cleanly catching accidental `prior` renormalization without requiring anything unspecified.
2. **Jacobian symmetry & PSD check (`verify_suite.py:217–221`)**: Since `dy[m,c]/dq[m,d] = Cov_w(v[:,c], v[:,d])`, the top-left `4x4` block `j[:, :4, :4]` is mathematically guaranteed symmetric PSD for any exact implementation; tolerances `sym_err <= 1e-10` and `min_eig >= -1e-10` are sound in `float64` (oracle achieved `sym_err <= 2.8e-17`).
3. **Frozen SHA-256 & per-scan worst SLA checks (`reference_ops.py:9–21`, `verify_suite.py:354–360`)**: Independently recomputed SHA-256 digests of `__init__.py`, `reader.py`, `rma.py` and exact prefix bytes up to `# === Extension point ===` of `svr.py` (4,793 bytes) and `tta.py` (2,436 bytes) — all 5 match `reference_ops.py` verbatim. Per-scan `pass_worst` is mathematically equivalent to `CONTRACT.md`'s worst-scan limit (`max_i e_i <= limit`).

## 7. Final Decision
Approved as **`ready_for_luna`** with score **`96 / 100`** and zero defects.
