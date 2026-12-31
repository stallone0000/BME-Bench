# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-289-ieeejbhi-improving-medical-visual`

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Real Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding Verification

| Check | Evidence | Status |
| --- | --- | --- |
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2025`, IEEE JBHI (`10.1109/jbhi.2025.3624382`, `arXiv:2506.10573v2` dated 7 Dec 2025) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists (`73,894` bytes, complete Sections I–VI + references) | PASS |
| Valid `paper.pdf` on disk | `file -L authoring/.../paper.pdf` -> `PDF document, version 1.7` | PASS |
| `PROVENANCE.md` Paper -> Code mapping | Maps Sections III.A–F, IV.A–E, V, VI, Eq. (1)–(12), Figs. 2–5 to exact upstream files & line ranges (`models/triplet_align/img_disease_encoder.py`, `models/place/place_module.py`, `datasets/utils.py`, `datasets/pretrain_dataset.py`) | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `11c165128f81e630eeab834a2d856f283eb9d374` (matches `seed_spec.json` & `PROVENANCE.md`) | PASS |
| Substantive upstream code on critical path | Verbatim `clones` + `MultiHeadedAttention` (`img_disease_encoder.py`), verbatim non-HOG `cal_cov_tool` (`datasets/utils.py`), and adapted `attend` (`place_module.py:cal_disease_loss`, `local_temperature=0.1`) in `environment/encoder.py` & `environment/alignment.py`, enforced via SHA-256 prefix check (`1467` / `2631` bytes) + isolated golden reader execution (`c2_standalone_bypass = 0.0`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- Ran comprehensive case-insensitive regex audit across the entire `tasks/bme-289-ieeejbhi-improving-medical-visual/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for:
  - Paper title, authors (`Jun Wang`, `Lixing Zhu`, `Xiaohan Yu`, `Abhir Bhalerao`, `Yulan He`), venue (`JBHI`), DOI (`10.1109`), arXiv/bioRxiv IDs, GitHub/GitLab URLs (`markin-wang`, `place_module`) -> **0 matches**.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) -> **0 matches**.
- `task.toml`: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `timeout_sec = 600.0`, and **no** `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Runtime Hygiene Gate

- **Authentic Biomedical Imaging Physics & Computation**:
  - Models frontal chest digital projection log-attenuation subtraction studies (`64×64` detector at `4 mm` pitch) under smooth bilateral lung-differential spatial warps, analytical Jacobian + isotropic magnification (`Sigma_det = M^2 R J Sigma_nom J^T R^T`), position-dependent attenuation calibration, nonuniform subtraction bias, opposing-tilt rib cage residuals, anatomical silhouettes, radiopaque devices (ECG leads, wires, clips), unreported distractor opacities, and correlated quantum mottle noise.
  - Requires paired-archive geometric/photometric calibration, report-only patch-covariance forecasting through `cal_cov_tool`, nuisance-robust elliptical opacity inference with calibrated absence estimation, and exact spatial/sentence cross-modal readout through `MultiHeadedAttention` and `attend`.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, preserves default `root` user, enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline on CPU (`gpus = 0`; no GPU compose required), deterministically (`site0_replay_after_24_sites` `max_abs_diff = 0.000e+00`), and well within resource limits (`2053.68 MiB <= 3072 MiB` combined RSS; `51.71s <= 575s` inner limit).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-Shortcut & No Recipe Leakage**:
  - Problem cannot be solved by self-fuzzing or a trivial closed-form shortcut; `CONTRACT.md` specifies exact geometry, physics assumptions, fixed readers, bounds, and float64 metrics without revealing any solver algorithm.
  - Information boundary is enforced at the process/IPC level: `candidate_worker.py` runs in an isolated child process with `/tests` removed from `sys.path`, and paired test images are never transmitted until `forecast()` returns and passes validation.
- **Oracle Integrity (`solution/solve.sh`)**:
  - Does not read `/tests/` or cheat. Preserves immutable prefixes via `sed '/^# === extension ===/q'`.
  - Implements genuine calibration (Hungarian matching + IRLS quadratic per-lung warp & attenuation fit), FFT rib-harmonic removal + DCT smooth background projection + regularized robust Gauss-Newton elliptical fitting, log-evidence support posterior, and exact quadratic factorization into `(queries, keys, mass, words, visual)`.
- **Discrimination Controls (verified in `authoring/.../b-controls/results/`)**:
  - `c1_nop`: `reward = 0.0` (`5/18` checks)
  - `c2_standalone_bypass`: `reward = 0.0` (`0/2` checks, blocked by SHA-256 prefix verification)
  - `c3_decoupled_static`: `reward = 0.0` (`20/30` checks, fails 10/12 metric checks)
  - `c4_strong_competent_baseline` (global affine cal + linear plane bg + matched-filter SNR): `reward = 0.0` (`23/30` checks, fails 5 distinct metric families: `Cov P/M`, `False P/M`, `Field M`, `Spatial M`, `Contrast M`)
  - `c5_bilateral_independent_baseline` (per-lung affine cal + linear gain + 2D quadratic bg + matched-filter): `reward = 0.0` (`24/30` checks, fails 5 distinct metric families: `Cov P/M`, `False M`, `Field M`, `Spatial M`, `Contrast M`)
- **Fair Oracle Headroom**:
  - All 12 continuous metric SLAs provide `>= +20.6%` headroom (above the `>= 15%` requirement):
    - `Covariance`: pooled `0.2472 <= 0.315` (`+21.5%`), max `0.2680 <= 0.345` (`+22.3%`)
    - `Miss`: pooled `0.1918 <= 0.265` (`+27.6%`), max `0.2660 <= 0.335` (`+20.6%`)
    - `False`: pooled `0.2262 <= 0.388` (`+41.7%`), max `0.3229 <= 0.490` (`+34.1%`)
    - `Field`: pooled `0.3014 <= 0.460` (`+34.5%`), max `0.3690 <= 0.540` (`+31.7%`)
    - `Spatial`: pooled `0.1128 <= 0.195` (`+42.2%`), max `0.1531 <= 0.236` (`+35.1%`)
    - `Contrast`: pooled `0.2403 <= 0.395` (`+39.2%`), max `0.3273 <= 0.480` (`+31.8%`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

- **Oracle (`bme-289-ieeejbhi-improving-medic__YhMwsgb`)**:
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: 1c8f93ab6da80c6f81d74a621b3077621d16b287e3539b07c4dc5921482d98b4`
  - `verifier/results.json`: `30/30` passed across all 8 families and 12 regimes (24 sites + replay), `elapsed_sec = 51.713`, `combined_peak_mib = 2053.68` (`worker_peak_mib = 809.59`).
  - Timestamp check confirms all task files predate the oracle receipt (`reward.txt` mtime `1798709023` > max task file mtime `1798708806`).
- **Nop (`bme-289-ieeejbhi-improving-medic__YSnyDzg`)**:
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, identical `task_checksum`
  - `verifier/results.json`: `5/18` passed (`NotImplementedError` in `forecast()`), `elapsed_sec = 1.522`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Prefix Integrity & Fixed Readouts (`golden_readers.py` vs `environment/encoder.py`, `alignment.py`, `CONTRACT.md`)**:
   - Independently recomputed SHA-256 of bytes preceding `# === extension ===`:
     - `encoder.py` (`1467` bytes): `86257b5e8c00ec369af722223f9aacc2a873e4c41c32e2b22b2f1e71f81da78f` -> exact match.
     - `alignment.py` (`2631` bytes): `e898e92d80963112a1b790cb9dc94094e1beede320b1520d3a45a80f1f842746` -> exact match.
   - `fixed_read` uses `MultiHeadedAttention(1, 8, dropout=0)` with identity linears, `planes[..., 5] == 1` yielding `p = mom[..., 5]`, zero-padded 5th slot in `attend(words, visual, F.pad(values, (0, 0, 0, 1)))`, and `fixed_covariance` uses 8×8 nonoverlapping patches + `torch.cov` (`/ 63`) + strict upper triangle (`offset=1`). Exact match to `CONTRACT.md`.
2. **Hard Invariant Bounds & Metric Formulas (`run_verifier.py` vs `CONTRACT.md`)**:
   - Checked `proxy in [0, 0.8]`, `mass in [0, 30]`, `F in [0, 0.35]`, `p in [0, 1.00001]`, `max|p - sum(M)| <= 1e-5` -> all match `CONTRACT.md` inclusive bounds verbatim.
   - Checked float64 formulas for `Covariance`, `Miss`, `False`, `Field`, `Spatial` (`d = max(sum(M), 1e-12)`, `1 - sum(min(M/d, T/sum(T)))`), and `Contrast` (`mean_S ||F/d - T|| / ||T||`), plus 2-site regime averaging, 12-regime unweighted pooling, and all 12 threshold constants -> 100% exact match.
3. **Hidden Phantom Coordinate & Parameter Conventions (`hidden_phantom.py` vs `CONTRACT.md`)**:
   - Verified `Y_GRID, X_GRID = np.mgrid[0:64, 0:64]`, `u = dx*cos(theta) + dy*sin(theta)`, `v = -dx*sin(theta) + dy*cos(theta)`, two findings per lung, interior centres, `s1 in [1.8, 5.0]`, `s2 in [0.88, 3.45]`, `peak in [0.058, 0.12]`, `±π` angle equivalence, 2–4 active rows in paired test with nonempty `S` and `U`, and noise-free report-only target. 100% fair and faithful to `CONTRACT.md`.
