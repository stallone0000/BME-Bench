# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1)

**Task ID:** `bme-269-npjdigitalme-handling-missing-moda` (`T11_BHI`, `neuro-signal`, CPU)  
**Verdict:** `ready_for_luna`  
**Audit Score:** **96 / 100**  
**Defects Found:** `0`

---

## 1. Full-Text 2025–2026 Paper & Official Repository Grounding

| Criterion | Verified Evidence | Status |
|---|---|---|
| Publication Year | `pub_year = 2026` (*npj Digital Medicine*, DOI `10.1038/s41746-026-02783-3`) in `seed_spec.json` | PASS |
| Full-Text PDF | `authoring/.../paper.pdf` exists, `3,804,950` bytes, valid `%PDF-1.7` header (36 pages) | PASS |
| Full-Text TXT | `authoring/.../paper.txt` exists, `99,385` chars (`>= 14,000` chars required) | PASS |
| Provenance Map | `PROVENANCE.md` maps Paper §§2.1–2.8, 4.1–4.7, Figs 1–2, Eqs 1–11 to 12 concrete upstream repo files + `LICENSE`; all 13 referenced files verified present on disk in `upstream-repo/` | PASS |
| Upstream Repo & SHA | `upstream-repo/` exists; `git rev-parse HEAD` == `b0331b68cf1a586e095198018de6144206f282ac` (exact match to `seed_spec.json`) | PASS |
| Critical-Path Integration | `environment/backbone.py` directly adapts `CategoricalFeatureTokenizer`, `Attention`, `MultiHeadAttention`, and `MultimodalSurvivalLearner.forward` from `CMC_utils/models/tabular/naim/{tabular_tokenizer,naim_maria}.py` and `CMC_utils/models/generic/multimodal_model.py`. `environment/survival.py` directly adapts `CoxLoss` (`torch.nn.Module`, `get_R_matrix`, `neg_par_log_likelihood`, `forward`) from `CMC_utils/losses/survival_losses.py`. Role B proved `standalone-bypass == 0.0` (`c2`, `3/4` fail on `coxloss_is_nn_module`) | PASS |

---

## 2. Day-1 Anonymity, Provenance Hygiene & Container Audit

- **Full-Task Regex Leak Scan (All 13 Files in `tasks/bme-269-npjdigitalme-handling-missing-moda/`):**
  - Scanned `instruction.md`, `task.toml`, `environment/{CONTRACT.md,Dockerfile,NOTICE,backbone.py,smoke.py,survival.py}`, `solution/solve.sh`, and `tests/{regimes.py,test.sh,verify.py,worker.py}` for paper title, author surnames, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, upstream repo identifiers (`CMC_utils`, `naim_maria`, `ODST`, `NSCLC`, `fruffini`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, task ID prefixes, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
  - Result: **13 / 13 files CLEAN (0 leaks)**.
- **Public Handoff Integrity:** All 8 public files match the exact SHA-256 digests in `PUBLIC-HANDOFF.md`. `environment/backbone.py` SHA-256 (`479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59`) matches `BACKBONE_SHA256` in `tests/verify.py`.
- **`task.toml` Hygiene:** `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T11_BHI"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, no `[verifier.environment]`.
- **`environment/Dockerfile` Hygiene:** Uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread caps (`OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically, and stays well within `<= 3072 MiB` RAM.
- **Script Permissions:** `tests/test.sh` (`0755`) and `solution/solve.sh` (`0755`) are executable.

---

## 3. Real-BME-Systems Authenticity, Anti-Shortcut & Fairness Gate

- **Authentic Biomedical Engineering Computation:** Solves multimodal thoracic oncology survival measurement-transfer and site calibration for a frozen masked-attention multimodal survival network (`MultimodalSurvivalLearner`) + tied-monthly-risk-set Cox partial-likelihood & Breslow baseline cumulative hazard calibration (`CoxLoss`). Genuine biomedical/statistical systems problem under unobserved dual-version cross-stream pipeline shifts, off-diagonal channel mixing, version-dependent shared cross-stream technical drift, severity-coupled version prevalence, multi-coordinate signed extraction bursts, referral-mix shift with genuine extreme disease readings, and MNAR modality loss. Not a JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Anti-Shortcut & No Recipe Leakage:** `CONTRACT.md` specifies the clinical/measurement setting, API contracts, exact math for `CoxLoss`/calibration and the 5 paired audit errors, tolerances, resource limits, and unrounded SLAs without leaking any closed-form restoration recipe.
- **Fairness & Oracle Headroom:** Every tested invariant, tolerance (`1e-12` determinism, `1e-10` 64-row `CoxLoss`, `1e-5` calibration), value bound (`[-12, 12]`, `b in [0.25, 2.0]`, `0 < h[0] <= h[1] <= h[2] <= 20`), metric formula, and threshold in `tests/` is explicitly specified in `CONTRACT.md`. Oracle achieves `>= +16.8%` headroom across all 10 pooled and max-regime continuous SLA axes (`+16.8%` binding on pooled Repair; `+21.8%` to `+35.0%` on all other 9 axes). Independent blind reference `c0` (written purely from `CONTRACT.md`) also passes `47 / 47` (`reward = 1.0`).
- **Baseline Discrimination (Verified in `b-controls/r1/logs/`):**
  - `nop`: `0.0` (`8 / 18`)
  - `c2` (standalone bypass dropping `CoxLoss(nn.Module)`): `0.0` (`3 / 4`)
  - `c3` (decoupled single-version OLS + median fill/clip): `0.0` (`12 / 47`)
  - `c4a` (competent per-stream 2-version robust IRLS + off-diagonal $A_{v,m}$ + cavity outlier detection + exact Cox calibration): `0.0` (`31 / 47`; fails 4/5 pooled and 5/5 max-regime axes)
  - `c4b` (competent joint 48-dim 2-version solver omitting shared cross-stream technical covariance & severity-version coupling): `0.0` (`19 / 47`; fails 5/5 pooled and 5/5 max-regime axes)
  - `c5` (archived Round-0 winning solver `openai/gpt-6.2-sol medium`, per-stream fallback): `0.0` (`12 / 47`; fails all 35/35 SLA checks across all 6 regimes)
- **Solution Integrity:** `solution/solve.sh` is self-contained, never reads `/tests/`, and writes only `/workspace/survival.py`.

---

## 4. Verified Role B Native Harbor 0.28.0 Receipts

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

| Run | Trial Directory | `reward.txt` | `exception_info` | Hidden Cases | Wall Time | Summed Peak RSS | Timeout Ratio (`600s / t`) |
|---|---|---:|---|---:|---:|---:|---:|
| **Oracle** | `bme-269-npjdigitalme-handling-mi__9gsVNtU` | **1.0** | `null` (`n_errored_trials: 0`) | **47 / 47** | `30.40 s` | `1157.56 MiB` (`<= 3072`) | **19.7×** (`>= 4×`) |
| **Nop** | `bme-269-npjdigitalme-handling-mi__3gUTqKR` | **0.0** | `null` (`n_errored_trials: 0`) | **8 / 18** | `7.82 s` | `1061.72 MiB` (`<= 3072`) | — |

- Oracle Harbor pooled metrics (`0.05114`, `0.08405`, `0.11392`, `0.00939`, `0.01897`) match `B-REPORT.md` identically across all 6 regimes and all 5 axes. (Minor non-defect note: `B-REPORT.md` reported earlier wall-time/RSS figures of `21.68s / 1165.64 MiB` vs. the latest Harbor run's `30.40s / 1157.56 MiB`; both pass with ~20× timeout headroom and >1.9 GiB RAM headroom.)

---

## 5. Independent Ground-Truth Spot-Checks (Executed in `bmebench-base-neuro-signal:arm64`)

1. **Tied-Month Cox Partial Likelihood & Breslow Cumulative Hazard (`verify.ref_cox_npll`, `verify.ref_calibrate`, `CoxLoss.forward`):** Verified against brute-force `CONTRACT.md` equations with heavy monthly ties; max absolute difference = `4.44e-16` for both `L(1, v)` and `h`. Flat-score tie-breaking returns exact smaller minimizer `b = 0.25`.
2. **Oracle `CoxLoss.calibrate` vs. Verifier Reference:** Tested on normal, flat, steep-positive, and anti-correlated scores; max `|db| = 0.00e+00`, max `|dh| = 4.44e-16` (tolerance `1e-5`).
3. **Order Metric with Exact Ties (`verify.compute_center_metrics`):** Vectorized `0.5 * (sign(s_i - s_j) - sign(r_i - r_j))` squared over ordered pairs `(i in E, t_i < t_j)` matches brute-force `CONTRACT.md` formula to `0.00e+00`.
4. **Survival Asymmetric Penalty (`w = (1, 0, -1)`):** Confirmed `|e| + max(w * e, 0)` doubles error for missing early mortality (`e > 0` at 12m) and overstating late mortality (`e < 0` at 60m).
5. **All 6 Hidden Regimes Contract Invariants (`tests/regimes.py`):** Verified shapes `(512, 3, 16)` / `(2560, 3, 16)`, complete panels, exact `NaN` alignment between `x_local` and `z_true`, non-empty clinical stream per patient, `>= 1` death by month 12, integer months in `[1, 72]`, non-empty clean/fault masks (`4.0%–7.0%` fault rate), non-empty withdrawal eligibility on all 3 streams, and genuine extreme disease readings (`max z` in `[5.01, 6.44]`).

---

## Final Decision

All hard-reject gates pass with zero defects. **Approved: `ready_for_luna` (score 96 / 100).**
