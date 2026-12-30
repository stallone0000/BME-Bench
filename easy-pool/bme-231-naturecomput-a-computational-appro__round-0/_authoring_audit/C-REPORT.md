# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-231-naturecomput-a-computational-appro`)

- **Task ID**: `bme-231-naturecomput-a-computational-appro` (`T05_CSB`, stack `compbio-gpu`)
- **Audit Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Iron Law: 2025–2026 Full-Text Paper & Official Repo Grounding
- **Publication Year & Paper Artifacts**:
  - `authoring/bme-231-naturecomput-a-computational-appro/seed_spec.json` confirms `pub_year = 2025` (*Nature Computational Science* 5(5), 405–417, DOI `10.1038/s43588-025-00796-8`).
  - `paper.txt` exists on disk (`65,419` bytes `>= 14,000` chars) and contains the full manuscript text.
  - `paper.pdf` exists on disk and is a valid 16-page PDF 1.7 document (`%PDF-1.7`).
- **Provenance Mechanism Map**:
  - `PROVENANCE.md` maps concrete manuscript sections, equations, and figures (§§2.1–2.7, 4.1–4.7, Eqs. 1–10, Table 1, Figs. 2–6) directly to upstream repository source files (`TVB/tvb_model_reference/src/Zerlaut.py:355–548`, `parameter_M_Berlin_new.py:14–52`, `MF_script_with_OS.py`, `functions.py`, `connectivity_68.zip`) and explicitly states scope and benchmark design choices.
- **Official Upstream Repository & Critical-Path Integration**:
  - `upstream-repo/` exists on disk with verified git `HEAD` `acdaf8c738c51c176aa576615b49b2c1a527ddc0` matching `seed_spec.json` and `PROVENANCE.md`.
  - Directly verified `environment/column.py` extracts the conductance-based AdEx mean-field transfer functions (`get_fluct_regime_vars`, `threshold_func`, `estimate_firing_rate`, `TF`, `advance`) and fitted transfer-function coefficients (`P_e`, `P_i`) from `Zerlaut.py` and `parameter_M_Berlin_new.py`.
  - `tests/verify_blind.py` enforces exact SHA-256 immutability of the 2,660-byte canonical prefix of `column.py` through the final statement of `advance`, and `F0_antibypass` runs a counterfactual `+0.08 Hz` drive-shift instrumentation on `column.advance` before importing `network`. Role B's `ctrl2_standalone_bypass` (inline copy + dead dummy calls) failed `0.0` (`12/91`, failing `F0_antibypass` and all 7 accuracy families).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- **Agent-Visible & Task-Tree Scan**: Ran exhaustive case-insensitive regex scans across all files in `tasks/bme-231-naturecomput-a-computational-appro/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title, author names (`sacha`, `tesler`, `cofre`, `destexhe`, `zerlaut`), venue, DOI, Research Square ID, GitHub/GitLab URLs, TVB/Berlin identifiers, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua`, `hf-mirror`, `modelscope`). **Result: 0 matches (`CLEAN_ZERO_MATCHES`)**.
- **Metadata & Hygiene**:
  - `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, and contains no `[verifier.environment]` block.
  - Zero symlinks or hidden dotfiles inside `tasks/bme-231-naturecomput-a-computational-appro/`.
  - All 7 public files match the SHA-256 digests recorded in `PUBLIC-HANDOFF.md`.

---

## 3. Real-BME-Systems Authenticity Gate
- **Domain Authenticity**: Authentic computational systems biology / multiscale cortical column modeling:
  1. Nonlinear hierarchical spatial Bayesian inverse calibration (`column.identify`) of regional excitatory/inhibitory synaptic decay times (`tau_e`, `tau_i`), spike-triggered adaptation (`b_e`), and tonic drive (`tonic`) across `N = 68` cortical regions under low-rank + nugget spatial covariance, nonsingular `2×2` sensor mixing, anisotropic colored noise, per-sweep Gaussian intercept/slope baseline drift, `5.5%` heavy-tailed (`10σ`) outlier innovations, and isolated/block missing frames.
  2. Whole-brain 68-region delayed-tract connected dynamical replay (`network.replay`) evaluating paired `sham` vs focal-stimulation `probe` trajectories over 120 steps (300 ms).
  - Clearly neither a synthetic stdin/stdout JSONL puzzle nor a black-box `sklearn`/`PyTorch` wrapper.
- **Container & Resource Discipline**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, performs no network access, and executes 100% offline deterministically.
  - `task.toml` requests `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0` (no GPU `docker-compose.yaml` required). Observed Harbor oracle peak total RSS is `712.9 MiB` (`< 3072 MiB` budget) and wall time is `17.17s` (`< 540s` worker budget).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate
- **Non-Triviality & Zero Recipe Leakage**: `environment/CONTRACT.md` specifies the generative physical/observation model, axes, units, timing, and grading metrics/thresholds without leaking any closed-form optimization recipe. The problem is non-convex, nonlinear-dynamical, and cannot be self-fuzzed or solved by KKT shortcuts.
- **Oracle Cleanliness**: Audited `solution/solve.sh`, `solution/inverse.py`, and `solution/connect.py`. Clean vectorized NumPy implementation using Schur-complement spatial pooling + iteratively reweighted Gauss-Newton/LM; strictly preserves the canonical prefix of `column.py`; zero reads of `/tests/` or external files.
- **Discrimination Matrix (Verified Against `b-controls/results_*/`)**:
  - `ctrl1_nop`: `reward = 0.0` (`4/91`)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`12/91`, fails `F0_antibypass` + all 7 accuracy families)
  - `ctrl3_decoupled_l2`: `reward = 0.0` (`26/91`, fails all 6 condition families + pooled)
  - `ctrl4_strong_2step_spatial` (competent 2-step Wiener spatial shrinkage): `reward = 0.0` (`53/91`, fails all 6 condition families + pooled)
  - `ctrl5_strong_hard_detrend` (competent spatial MAP + hard linear detrend): `reward = 0.0` (`65/91`, fails all 6 condition families + pooled)
  - `ctrl6_strong_huber_irls` (competent spatial MAP + Gaussian drift + Huber IRLS): `reward = 0.0` (`89/91`, fails `F1_wake` & `F5_drift_contrast`)
  - `ctrl0_blind_independent_solver`: `reward = 1.0` (`91/91`)
- **Oracle Headroom**: Verified directly from Harbor oracle `verifier/results.json`: minimum pooled headroom is `+23.7%` (`tonic`: `0.06450 <= 0.08450`), minimum worst-condition headroom is `+24.9%` (`tonic`: `0.07394 <= 0.09850`), all well above the `>= 15%` fairness requirement. Zero host-load microbenchmarks.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
- **Timestamp & Checksum Integrity**: All files under `tasks/bme-231-naturecomput-a-computational-appro/` have latest mtime `2026-12-30 19:42:12 +0800`, preceding both Harbor jobs (`19:45:42` oracle, `19:46:01` nop). Both Harbor `result.json` files record identical `task_checksum = d32ca50e37f5ec324f3ef29ea2a5abdb1c3a57d30ef6c3bce944d2365ee3cccf`.
- **Harbor Oracle Receipt** (`synth/b-verify-jobs/bme-231-naturecomput-a-computational-appro-oracle/bme-231-naturecomput-a-computati__zE5qCQt`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `exception_info = null`, `reward_valid = true`, verifier duration `21.68s` (`27.7×` below `600.0s` timeout).
  - `verifier/results.json`: `91 / 91` passed across all 11 families (`F0_integrity`, `F0_antibypass`, `F0_edge_determinism`, `F0_main_contract_physics`, `F1_wake`–`F6_kinetics_connectome`, `F7_pooled_sla`); `identify = 15.373s`, `replay = 1.494s`, `child_rss = 338.4 MiB`, `total_rss = 712.9 MiB`.
- **Harbor Nop Receipt** (`synth/b-verify-jobs/bme-231-naturecomput-a-computational-appro-nop/bme-231-naturecomput-a-computati__mVhbFz5`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `exception_info = null`, `reward_valid = true`, verifier duration `1.94s`.
  - `verifier/results.json`: `4 / 91` passed, `87 / 91` failed cleanly on `NotImplementedError`.

---

## 6. Ground-Truth Spot-Check (`tests/verify_blind.py` vs `environment/CONTRACT.md`)
1. **Immutable `column.py` Canonical Prefix**: Verified `CANONICAL_PREFIX_LEN = 2660` and `CANONICAL_PREFIX_SHA256 = ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6` against `environment/column.py`. Byte 2660 terminates precisely at the end of `return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW`, matching `CONTRACT.md` ("preserve the bytes from the beginning through the last statement of advance").
2. **Observation, Drift, Spatial Field & Outlier Model**: Verified `verify_blind.py` samples calibration frame `m` after step `2m+1` (`k & 1`), applies `sensor @ (ln(1+E), ln(1+I))`, adds `color @ (intercept + slope * (2m/(M-1)-1) + innov)` with `std = 1.6*drift`, `0.95*drift`, and `0.945 N(0,1) + 0.055 N(0,100)` innovations, and constructs `z` with covariance `(1-q^2) basis basis^T + q^2 I` mapped via `mean + spread * tanh(0.7 z)` — exact 1:1 agreement with `CONTRACT.md`.
3. **Delayed Connected Replay & SLA Formulas**: Verified `sim_replay_exact` clamps history ticks `<= 0` to `start[..., 0]`, stores state *after* step `k` at output index `k`, orders arms `(sham, probe)`, enforces `2e-7 + 2e-7 * |recon|` consistency tolerance, and evaluates spread-normalized parameter MAE, `asinh(|d|/0.02)` population loss, and `asinh(|d_probe - d_sham|/0.001)` evoked loss over steps `12..L-1` against the exact pooled (`0.103, 0.077, 0.129, 0.0845, 1.18, 0.833`) and per-condition (`0.128, 0.091, 0.162, 0.0985, 1.406, 1.30`) limits in `CONTRACT.md`.

---

## Final Decision
All gates pass with **0 defects** and **score 96 / 100**. Approved **`ready_for_luna`**.
