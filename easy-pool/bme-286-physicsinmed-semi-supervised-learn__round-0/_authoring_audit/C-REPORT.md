# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-286-physicsinmed-semi-supervised-learn`

**Verdict**: `ready_for_luna`  
**Score**: **96 / 100**  
**Defects**: None (`0`)  
**Audited Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-286-physicsinmed-semi-supervised-learn`  
**Audited Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-286-physicsinmed-semi-supervised-learn`

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Grounding (PASS)

| Check | Result | Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2026` (*Physics in Medicine & Biology* 71(2), 025005, DOI `10.1088/1361-6560/ae36df`; arXiv:2503.05367v2, 12 Sep 2025). |
| `paper.txt` exists & `>= 14,000` chars | **PASS** | Symlink resolves to prefetched full text: **62,793 bytes** (`>= 14,000` chars), verified header matches title/authors/abstract/sections. |
| `paper.pdf` exists & valid PDF | **PASS** | Symlink resolves to valid **8.7 MB PDF 1.7** document (`file -L` verified). |
| `PROVENANCE.md` section-to-code mapping | **PASS** | Explicitly maps Paper Sections III.A–III.E & IV.A–C (Figs 1–11, Eqs 1–9) to upstream files and line numbers (`src/train_regfixmatch.py` lines 56–102, `src/data_load.py` lines 125–203, `src/model_load.py` lines 157–178) and documents bug fixes & MIT license (`UPSTREAM-LICENSE`). |
| `upstream-repo/` exists at exact `head_sha` | **PASS** | `git rev-parse HEAD` == `98a34c294e0c2287a9352b3a0c3b485cc3c8db6c`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive source-code integration on critical path | **PASS** | Direct inspection confirms `environment/training.py` lines 31–68 retain the upstream `src/train_regfixmatch.py` lines 58–100 weak-view stacking (`weak_stacked`, `wp2_list`), per-subject dispersion gating (`std < tau`), detached mean pseudo-label, supervised L1 (`l1`), weak/strong consistency L1 (`l2`), normalized pseudo-label loss (`l3 / n_ps`), and `total_loss = l1 + alpha1 * l2 + alpha2 * l3 / n_ps` (while fixing upstream view-major chunking and `no_grad` scope). `environment/data_load.py` preserves the `Dose_Data` 3-channel `(ct, pet, mask)` organ interface from `src/data_load.py` lines 125–172. Both `extract.py` and `training.py` are SHA-256 locked by `tests/verifier_core.py`, and Role B proved `ctrl2_bypass = 0.0`. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Regex scan across entire `tasks/bme-286-physicsinmed-semi-supervised-learn/`**: **ZERO matches** for author surnames (`zhang`, `bousse`, `pham`, `kuangyu`, `bert`), upstream repo/method names (`semidose`, `regfixmatch`), paper title/venue/DOI/arXiv/GitHub/GitLab URLs (`2503.05367`, `10.1088`, `ae36df`, `1361-6560`, `physics in medicine`, `github.com`, `gitlab.com`, `arxiv`, `biorxiv`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **Manual review of all agent-visible files** (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/*.py`): completely clean; no `README.md` in task root.
- **`task.toml` hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Container & Runtime Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`) and `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically (`torch.use_deterministic_algorithms(True)`, fixed RNG seeds). Peak memory (`743.74 MiB`) is well under the `3072 MiB` (`3 GiB`) cap, and runtime (`23.88 s`) is `25.1x` under the `600 s` budget.
- **Authentic Biomedical Engineering Computation**: Genuine quantitative nuclear medicine / targeted radionuclide therapy internal dosimetry inverse problem — coronal PET forward/inverse imaging with separable discrete Gaussian detector PSF, global 2D motion + differential intraperitoneal (`liver, spleen, pancreas`) vs retroperitoneal (`kidneys`) abdominal respiratory shifts, 7-component anatomical unmixing (6 OARs + circulating soft-tissue background), Poisson noise + localized unsegmented abdominal focal contamination, and two-compartment biokinetics (2 h diagnostic PET to 7.4 GBq $^{177}\text{Lu}$-like 0–480 h local energy deposition absorbed dose in Gy), tightly coupled to the upstream semi-supervised weak/strong domain-adaptation regression loop (`training.py`). Not an offline JSONL puzzle and not a black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit (PASS)

- **No Shortcut / No Recipe Leak**: Problem requires solving a coupled non-convex discrete displacement + PSF-deconvolved regional unmixing + focal-robust variance-weighted estimation + clearance-aware log-biokinetic feature representation task. `CONTRACT.md` defines the physical forward model, coordinates, units, blur truncation, evaluation metrics, and limits cleanly without leaking Gram-matrix profiling, Cauchy IRLS weights, or exact encoder feature formulas.
- **Solution Integrity**: `solution/solve.sh` is 10 lines, injects `solution/recovery` and `solution/features` into `/workspace/data_load.py` and `/workspace/model_load.py`, runs `smoke.py`, and never accesses `/tests/` or cheats.
- **SHA-256 Alignment**: Verified all 5 file hashes in `tasks/.../environment/*.py` match `EXPECTED_IMMUTABLE_SHA256` and `STARTER_EDITABLE_SHA256` in `tests/verifier_core.py` byte-for-byte.
- **Wrong-Control Discrimination (Verified directly in `b-controls/logs/`)**:
  - `ctrl1_nop`: **0.0** (`5/8`, fails `modified_data_load.py`, `modified_model_load.py`, `smoke_interface`).
  - `ctrl2_bypass` (standalone bypass ignoring PET): **0.0** (`11/12`, fails `physical_responsiveness` with `mean_abs_delta = 0.0`).
  - `ctrl3_naive_roi`: **0.0** (`23/84`, exceeds `(0, 200]` Gy dose bound on `site_01_nominal`).
  - `ctrl4_strong_competent` (classical PSF + 25-shift global registration + 7-component ridge unmixing + 6-feature log-biokinetic encoder): **0.0** (`36/84`, fails all 12 sites + dose bound overflow).
  - `ctrl4b_strong_no_resp` (strong ablation with exact PSF + global shift + Poisson WLS + focal IRLS, omitting only differential respiratory motion): **0.0** (`38/89`, fails 4/5 pooled SLAs and 12/12 sites).
  - `ctrl4c_strong_no_focal` (strong ablation omitting only focal-robust weighting): **0.0** (`87/89`).
  - `ctrl4d_strong_no_blur` (strong ablation with exact differential motion + Poisson WLS + focal IRLS + oracle encoder, omitting only PSF blur): **0.0** (`64/89`, fails 4/5 pooled SLAs and 10+ sites).
  - **Bonus Fairness Confirmation**: Role B's independent blind solver (`ctrl5_blind_full_physics`, written from `CONTRACT.md` alone) passed **89/89** checks (`reward = 1.0`).
- **Oracle Headroom**: Pooled headroom ranges from **25.29%** (`bulk`: `5.5287 <= 7.4`) to **55.63%** (`repeat`: `6.0337 <= 13.6`); worst-site headroom is **>= 37.67%** across all individual metrics and **43.45%** on worst-site joint RMS (`0.7238 <= 1.28`), all comfortably above the `>= 15%` fairness requirement.

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Re-Run Needed)

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-286-physicsinmed-semi-supervised-learn-oracle/bme-286-physicsinmed-semi-superv__vnd7Atm/`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`, `task_checksum: 380f6aecd30f498f6c574402024073f426c6de7df0b3aa5750a4b7af41e47038`
  - `verifier/results.json`: **89 / 89** checks passed across all 15 families (10 integrity/interface + 12 clinical/physical sites × 6 + 5 pooled SLAs + 2 resource gates), `total_sec = 23.878 s`, `peak_rss_mib = 743.74 MiB`.
- **Nop (`bme-286-physicsinmed-semi-supervised-learn-nop/bme-286-physicsinmed-semi-superv__HfWmvKR/`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`, identical `task_checksum: 380f6aecd30f498f6c574402024073f426c6de7df0b3aa5750a4b7af41e47038`.
  - `verifier/results.json`: **5 / 8** checks passed (failed `modified_data_load.py`, `modified_model_load.py`, `smoke_interface`).
- **Timestamp Consistency**: Newest file in `tasks/bme-286-physicsinmed-semi-supervised-learn/` (`tests/verifier_core.py`, `17:50:29`) strictly precedes both Harbor verification jobs (`18:00:11` oracle, `18:01:01` nop).

---

## 6. Hidden Ground-Truth Spot-Checks vs `CONTRACT.md` (3/3 PASS)

1. **Separable Discrete Gaussian Detector Blur & Shift Ordering** (`tests/verifier_core.py` lines 88–103 & 834–845 vs `CONTRACT.md` "Physical scope"):
   - `CONTRACT.md` requires displacing the emission projection first (zeroing outside material), then blurring with a separable unit-sum discrete Gaussian at integer offsets through radius `floor(4*sigma + 0.5)` inclusive with zero padding and no edge renormalization.
   - `verifier_core.py` applies `shift_2d` (zero-padded, no wraparound) followed by `blur_separable` using `radius = int(np.floor(4.0 * sigma + 0.5))` and `convolve1d(..., mode="constant", cval=0.0)`. **Exact match.**
2. **Tails Loss, Tie-Breaking & One-Sided Zero Denominator** (`tests/verifier_core.py` lines 955–966 vs `CONTRACT.md` "Evaluation"):
   - `CONTRACT.md` defines `e = p/y - 1`, per-organ sorting by increasing `y` breaking ties by original subject index before shuffling, 20-subject quartiles, one-sided `max(-e, 0)` (highest quartile) and `max(e, 0)` (lowest quartile) with zeros included in the denominator, and `Tails = (2H + C) / 3` multiplied by 100.
   - `verifier_core.py` uses `np.argsort(y_true[:, k], kind="mergesort")` (stable tie-breaking by original index `0..79`), slices `order[:20]` and `order[-20:]`, averages `np.maximum(-e[high_q, :, k], 0.0)` and `np.maximum(e[low_q, :, k], 0.0)` across all 6 organs × 20 subjects × 2 repeats, and computes `(2.0 * h_mean + c_mean) / 3.0`. **Exact match.**
3. **Repeatability, Kidney-to-Liver Balance & Joint Site RMS** (`tests/verifier_core.py` lines 968–971 & 1317–1320 vs `CONTRACT.md` "Evaluation"):
   - `Repeat`: `100 * mean(|pred[:,0,:] - pred[:,1,:]| / y_true)` — matches `CONTRACT.md`.
   - `Balance`: `100 * mean(|log(pred[:,:,1]/pred[:,:,0]) - log(y_true[:,None,1]/y_true[:,None,0])|)` with organ `0 = liver`, `1 = kidneys` — matches `CONTRACT.md`.
   - `Joint site limit`: `sqrt(mean((site_loss_m / pooled_ceiling_m)^2)) <= 1.28` inclusive in `float64` — matches `CONTRACT.md`.
   - Batch-composition & order independence (`N=24` standalone vs reversed inside `N=100` mixed batch, `tol = 1e-6 + 1e-5 * abs(first)`): directly enforces `CONTRACT.md` per-scan independence. **Exact match.**

---

## Final Decision

All mandatory authenticity, grounding, anonymity, fairness, control-discrimination, and native Harbor 0.28.0 receipt checks pass with **zero defects**. Approved as **`ready_for_luna`** with score **96 / 100**.
