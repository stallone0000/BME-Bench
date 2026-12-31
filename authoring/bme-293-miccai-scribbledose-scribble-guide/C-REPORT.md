# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-293-miccai-scribbledose-scribble-guide`
- **Theme / Stack**: `T10_TDST` / `physics-robotics` (CPU, `bmebench-base-physics-robotics:arm64`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **97 / 100** (0 real defects)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Seed metadata (`seed_spec.json`)**: `pub_year = 2026` (`in (2025, 2026)`), `paper_url = https://arxiv.org/pdf/2605.11555v2.pdf`, `repo_url = https://github.com/icherishxixixi/scribbledose`, `head_sha = 8d41857c478d42b55a192b273579c76e8d4a0364`.
- **Local paper artifacts**:
  - `paper.txt` exists on disk: **28,160 bytes** (`>= 14,000` chars).
  - `paper.pdf` exists on disk: valid **PDF 1.7, 10 pages**, title *ScribbleDose: Scribble-Guided Dose Prediction in Radiotherapy*.
- **Local upstream repository (`upstream-repo/`)**:
  - Exists on disk with exact `HEAD` SHA `8d41857c478d42b55a192b273579c76e8d4a0364` matching `seed_spec.json`.
  - `PROVENANCE.md` explicitly maps paper sections/equations/figures (§2.1 Eqs. 1–5 & Fig. 2a, §2.2 Eqs. 6–8 & Fig. 2b, §§3.1–3.2 Tables 1–2 & Fig. 3) to upstream repo files (`model/DoseSCP/prototype.py`, `utils/boundary_utils.py`, `model/DoseSCP/dosesp.py`, `utils/ptv_utils.py`, `evaluate.py`) and task modules (`prototype.py`, `boundary.py`, `guidance.py`).
- **Substantive upstream integration on the critical execution path**:
  - `environment/prototype.py` embeds `PrototypeHead3D` verbatim from `upstream-repo/model/DoseSCP/prototype.py`.
  - `environment/boundary.py` embeds `get_sobel_3d`, `ensure_5d`, `extract_prob_boundary`, `extract_supervoxel_boundary`, `gaussian_kernel_3d`, and `gaussian_blur_3d` verbatim from `upstream-repo/utils/boundary_utils.py` (only changing default `device="cpu"` and cleaning a comment).
  - `environment/guidance.py` embeds the detached multi-scale structure-guided attention `Guidance.forward` verbatim from `upstream-repo/model/DoseSCP/dosesp.py` lines 288–320.
  - `tests/run_verifier.py` enforces pre- and post-run SHA-256 verification on `engine.py`, `boundary.py`, and frozen prefixes through `# Editable extension` in `prototype.py` (1358 bytes) and `guidance.py` (1113 bytes), and executes those verified upstream operators in an isolated parent process namespace. Confirmed `02_standalone_bypass` fails immediately (`0.0`, `0/2` checks).
  - Upstream MIT `LICENSE` is retained verbatim exclusively inside private `tests/LICENSE` (`diff -u` clean).

---

## 2. Day-1 Anonymity & Infrastructure Hygiene Audit (PASS)

- **Agent-visible surface (`instruction.md`, `environment/**`, `task.toml`)**:
  - Zero paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
  - Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Zero symlinks or archive files in `tasks/bme-293-miccai-scribbledose-scribble-guide/`.
- **`task.toml`**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]`.
- Minor non-blocking note: `tests/phantoms.py:118` (private verifier, invisible to agent) uses the generic hyphenated phrase `"scribble-dose phantom"` in a docstring; `authoring/.../PUBLIC-HANDOFF.md` has a 1-character omission in its printed SHA-256 for `environment/prototype.py` (`...6e81e5a...` instead of `...6e081e5a...`), whereas the actual file and `tests/run_verifier.py`'s frozen-prefix SHA-256 match verbatim. Neither impacts task soundness or agent-visible anonymity.

---

## 3. Real-BME-Systems Authenticity Audit (PASS)

- **Container & runtime environment**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-physics-robotics:arm64`, preserves default root user, sets 2-thread deterministic env vars (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline with zero package installs.
  - Memory & runtime well within budget: Harbor oracle combined peak RSS **1355.02 MiB** (`<= 3072 MiB` / `3 GiB`), runtime **63.535 s** (`<= 570 s` cap, `9.44×` margin below `600 s` Harbor timeout).
- **Biomedical engineering authenticity**:
  - Solves a coupled 3D radiotherapy problem: sparse axial scribble propagation on anisotropic CT volumes (`(16, 36, 36)`, spacing `(2.45–3.30, 2.0, 2.0)` mm) under realistic acquisition degradations (3D shading bias, baseline HU offset, correlated noise, PSF blur, streak/banding artifacts, high-HU bone and same-contrast distractors, curved abutting tubular OARs) fed through frozen upstream `PrototypeHead3D`, 3D Sobel/Gaussian boundary priors, and dual-resolution `Guidance` gating into asymmetric DVH-driven dose optimization (`D95`, `D2/D98/D50` homogeneity, OAR mean + top-10% tail sparing, normal-tissue spill, strict `mean_T > mean_O` ordering).
  - Clearly neither a stdin/stdout JSONL puzzle nor a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Anti-shortcut**:
  - Hidden ground-truth `T`/`O` masks and 5 competing asymmetric/percentile DVH metrics through fixed nonlinear `Guidance` + dual-scale Gaussian spread prevent self-fuzzing or trivial closed-form KKT shortcuts.
  - `CONTRACT.md` specifies exact conventions, operators, and acceptance formulas without leaking any algorithm recipe.
  - `solution/solve.sh` cleanly truncates `prototype.py` and `guidance.py` at `# Editable extension` and appends `prototype.inc` / `guidance.inc`; zero reads of `/tests/`, zero frozen-file tampering, zero case lookups.
- **Fairness & Oracle Headroom**:
  - Every tested shape, dtype, bound, tie-breaking rule, hard invariant, metric formula, and ceiling is explicitly stated in `instruction.md` + `environment/CONTRACT.md`.
  - Pooled oracle headroom across all 5 axes (`>= 15%` required): `structure` **62.87%**, `cold` **36.51%**, `hot` **25.79%**, `organ` **26.01%**, `spill` **18.67%**.
  - Worst-of-12-regimes oracle headroom across all 5 axes: `structure` **34.11%** (`R12`), `cold` **49.08%** (`R12`), `hot` **32.13%** (`R12`), `organ` **21.82%** (`R02`), `spill` **17.74%** (`R04`).
  - Zero host-load microbenchmarks.
- **Wrong-control & strong-baseline discrimination (verified directly in `b-controls/out/`)**:
  - `01_nop`: `reward = 0.0` (`4/212`, `12/12` regimes failed).
  - `02_standalone_bypass`: `reward = 0.0` (`0/2`, halted by `frozen_files_pre`).
  - `03_decoupled_static`: `reward = 0.0` (`7/212`, `12/12` regimes failed).
  - `04_strong_competent_baseline` (3D IRLS bias-corrected seeded segmentation + morphological rim/OAR guard + 3-step residual dose): passes `structure` (`0.0477`), `organ` (`0.0792`), `spill` (`0.2061`), but fails **`reward = 0.0`** (`122/212`, `12/12` regimes failed on `cold = 0.1787` and `hot = 0.0533`).
  - `05_strong_dose_weak_seg`: `reward = 0.0` (`7/212`, `12/12` regimes failed).
  - `06_strong_inverse_symmetric` (3D bias-corrected seeded segmentation + 35-step Nesterov exact-adjoint projected inverse solver with symmetric L2 target loss): passes `structure` (`0.0477`), `organ` (`0.0552`), `spill` (`0.1860`), but fails **`reward = 0.0`** (`160/212`, `12/12` regimes failed on `cold = 0.1729` and `hot = 0.0676`).

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check (PASS)

- **Harbor `oracle` receipt** (`synth/b-verify-jobs/bme-293-miccai-scribbledose-scribble-guide-oracle/bme-293-miccai-scribbledose-scri__x29CNBy`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info = null`, `verifier_result = {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `212 / 212` checks passed (`7` `F00` integrity/determinism/resource checks + `192` hidden cases + `12` regime SLAs + `1` `F13` pooled SLA), `elapsed_sec = 63.535`, `peak_rss_mib = 1355.02`.
  - Extrema across all 192 hidden cases: `max(max_dose) = 1.06809 <= 1.30`, `max(oar_mean) = 0.07775 <= 0.125`, `min(D95) = 0.90614 >= 0.745`.
- **Harbor `nop` receipt** (`synth/b-verify-jobs/bme-293-miccai-scribbledose-scribble-guide-nop/bme-293-miccai-scribbledose-scri__nbi9vaz`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info = null`, `verifier_result = {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `4 / 212` checks passed, `elapsed_sec = 11.061`, `peak_rss_mib = 1311.0`.
- **Direct container spot-checks against `CONTRACT.md`** (executed inside `bmebench-base-physics-robotics:arm64` with `--network none`):
  1. `_quantile_linear` vs `np.percentile(..., 100 - q, method="linear")` across `n in {1, 7, 100, 313}` and `q in {98, 95, 50, 2}`: exact agreement (`< 1e-14`).
  2. First-channel-wins stroke argmax tie-breaking and `evaluate_case_metrics` (`structure`, `cold`, `hot`, `organ`, `spill`, `D95`): exact agreement with `CONTRACT.md`.
  3. 24 sampled hidden phantoms across all 12 regimes (`c00`, `c15`): all obey shape `(16, 36, 36)`, `float32`/`uint8`, spacing `dz in [2.509, 3.299] <= 3.30` and `dy=dx=2.0`, disjoint `T & O`, tubular `O` traversing all 16 slices, and interior strokes strictly inside true masks with all 3 classes marked.
  4. `engine.py` vs `tests/run_verifier.py` dose `float32` dtype consistency: `max_diff = 0.0`.

---

## Final Verdict

All hard gates pass with zero real defects and strong headroom/discrimination margins. Approved as **`ready_for_luna`**.
