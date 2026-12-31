# Role C Independent Quality, Real-Systems & Anonymity Audit — `bme-269-npjdigitalme-handling-missing-moda`

- **Task ID**: `bme-269-npjdigitalme-handling-missing-moda`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Audit Verdict**: **`ready_for_luna`**
- **Quality Score**: **95 / 100**
- **Real Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Repo Verification

| Check | Status | Verified Evidence |
|---|---|---|
| Publication Year (`2025–2026`) | PASS | `seed_spec.json`: `pub_year = 2026`, *npj Digital Medicine*, DOI `10.1038/s41746-026-02783-3` |
| Full-Text `paper.txt` (`>= 14,000` chars) | PASS | `authoring/.../paper.txt` exists (`100,006` bytes) |
| Valid `paper.pdf` | PASS | `authoring/.../paper.pdf` exists, valid 36-page PDF (`pdfinfo` title matches paper) |
| `PROVENANCE.md` Section/Eq -> Repo Mapping | PASS | Maps `§§2.1–2.8`, `§§4.1–4.7`, `Figs 1–2`, `Eqs 1–11` to 12 concrete upstream `.py` files + `LICENSE`; all 13 verified present on disk |
| `upstream-repo/` Exact `head_sha` | PASS | `git -C upstream-repo rev-parse HEAD` = `b0331b68cf1a586e095198018de6144206f282ac` (exact match to `seed_spec.json` and `PROVENANCE.md`), origin `https://github.com/fruffini/handling_missing_modalities_nsclc` |
| Substantive Upstream Code on Critical Path | PASS | Verified side-by-side: `environment/backbone.py` directly adapts upstream `CategoricalFeatureTokenizer`, masked `Attention`/`MultiHeadAttention`, and `MultimodalSurvivalLearner.forward` gather/scatter/concatenation; `environment/survival.py` directly adapts upstream `CoxLoss` (`torch.nn.Module`, `get_R_matrix`, `neg_par_log_likelihood`, `forward`). Role B verifies exact SHA-256 of `backbone.py` (`479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59`), intact `CoxLoss`, and `standalone_bypass == 0.0` (8/30). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Full-Tree Regex Scan** over `tasks/bme-269-npjdigitalme-handling-missing-moda/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) checked all paper author surnames, paper title, venue (`npj`, `digital medicine`), DOI (`10.1038`, `s41746`), arXiv/bioRxiv IDs (`2601.10386`), GitHub/GitLab URLs, upstream repo/architecture acronyms (`fruffini`, `handling_missing_modalities`, `naim`, `odst`, `maria`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and `[verifier.environment]`:
  - **Result**: **0 matches (`CLEAN`)**.
- **`environment/NOTICE`**: Contains only anonymous CC BY-NC 4.0 attribution pointer with no identifying paper/author/repo strings.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `category = "T11_BHI"`, `difficulty = "hard"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, and no `[verifier.environment]`.
- **Public SHA-256 Integrity**: All 8 public files match `PUBLIC-HANDOFF.md` bit-for-bit.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Multi-modal thoracic oncology survival transfer pipeline operating through the frozen PyTorch `MultimodalSurvivalLearner` (clinical, planning CT, and biopsy slide descriptor branches with missing-feature attention masking, absent-branch zeroing, and depth-2 soft-tree interaction readout) and right-censored `CoxLoss` Breslow calibration. Requires separating biological signal from channel biases, correlated specimen shifts, measurement noise, and sparse/bursty extraction errors under informative missingness and cohort shifts, while preserving modality-withdrawal prognostic signal. Not an offline JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, preserves default `root` user, caps math/torch threads to 2 (`OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically (`max_dy = 0.0`, `db = 0.0` across intervening center draws).
  - CPU-only (`gpus = 0`), peak RSS `591.18 MiB` (`<= 3072 MiB` budget), runtime `57.94s` (`<= 600s`, `10.4×` margin).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No Algorithm Leakage / Anti-Shortcut**: `environment/CONTRACT.md` specifies phenomenology, I/O contracts, statistical target definitions (Breslow partial likelihood & cumulative hazard), and the 5 scoring metrics/SLAs without leaking closed-form `restore` recipes. `solution/solve.sh` is self-contained, never accesses `/tests/`, and preserves upstream `CoxLoss` intact.
- **Oracle Headroom (`>= 15%` required on all continuous metrics)**:
  - Pooled: Transfer `+20.1%`, Early `+32.7%`, Late `+29.7%`, Order `+31.0%`, Withdrawal `+25.0%`.
  - Max-Regime: Transfer `+22.8%` (`0.07180 <= 0.09300`), Early `+38.3%` (`0.01666 <= 0.02700`), Late `+25.1%` (`0.02130 <= 0.02845`), Order `+32.5%` (`0.14521 <= 0.21500`), Withdrawal `+27.9%` (`0.03444 <= 0.04780`).
- **Baseline Discrimination**: Verified in `B-REPORT.md` and `authoring/.../b-controls/logs/`:
  - `nop`: `0.0` (6/30)
  - `standalone_bypass`: `0.0` (8/30)
  - `naive_decoupled`: `0.0` (9/30)
  - `strong_invreg` (Control 4A — exact Cox/Breslow + Huber/Ridge inverse regression + MAD clip): `0.0` (13/30, fails 12/12 regimes)
  - `strong_diag_em` (Control 4B — exact Cox/Breslow + forward Huber + Cohort EM + MV outlier detector, diagonal `Sigma_e`): `0.0` (14/30, fails 12/12 regimes)
  - `strong_panel_corr_wiener` (Control 4C — exact Cox/Breslow + correlated panel Wiener + MAD clip): `0.0` (13/30, fails 12/12 regimes)
  - Additionally, an independent Bayesian EM alternative solver (`control0_alt_bayesian_em`) passed 29/30 checks (all 5 pooled SLAs and 11/12 regimes, missing only `R09` transfer by `0.00148`), demonstrating genuine multi-approach solvability without overfitting to `solve.sh`.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

- **Oracle Job** (`synth/b-verify-jobs/bme-269-npjdigitalme-handling-missing-moda-oracle/bme-269-npjdigitalme-handling-mi__gfK9oBX`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `reward_valid = true`, `exception_info = null`, `task_checksum = 9db7aaca6555c048c8a395e2ab46fd35fcc20e24c3a701fd394c74faa9492e14`.
  - `verifier/results.json`: `30/30` passed across all 7 families (36 hidden draws across 12 regimes), `elapsed_sec = 57.943`, `peak_rss_mib = 591.18`.
- **Nop Job** (`synth/b-verify-jobs/bme-269-npjdigitalme-handling-missing-moda-nop/bme-269-npjdigitalme-handling-mi__DSGw9gH`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `reward_valid = true`, `exception_info = null`, identical `task_checksum`.
  - `verifier/results.json`: `6/30` passed, `24/30` failed cleanly on `NotImplementedError`.
- **Freshness**: All files in `tasks/bme-269-npjdigitalme-handling-missing-moda/` have mtimes strictly earlier than the Harbor runs (`<= 14:41:05` vs Harbor start `14:41:22`).

---

## 6. Direct Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **All 5 Error Metric Formulas (`tests/regimes.py:eval_draw_metrics` vs `CONTRACT.md`)**:
   - `Transfer`: pooled cellwise MAE over all observed cells across historical + evaluation without equalizing streams — exact match.
   - `Early` / `Late`: `mean(|e| + max(e, 0))` on `(12, 36)` months and `mean(|e| + max(-e, 0))` on `(36, 60)` months over evaluation patients — exact match.
   - `Order`: exact censor-comparable historical pairs `(i in E, t[i] < t[j])`, zero-tolerance `np.sign`, regime RMS `sqrt(mean(order_sq))`, pooled arithmetic mean over 12 regimes — exact match.
   - `Withdrawal`: stream-specific mask (`has_stream[:, m] & other`), zeroed branch recomputation holding calibration fixed, `mean(|b(s - s-) - B(r - r-)|)` equally averaged over 3 streams — exact match.
2. **Adversarial Calibration Boundary Tests (`tests/verify.py:234-291`)**:
   - Verified all 4 cases (`cal_boundary_low_slope` hitting `b=0.25`, `cal_boundary_high_slope` hitting `b=2.0`, `cal_early_only_deaths` with `h[0]==h[1]==h[2]`, and `cal_uncentered_shift_heavy_ties` with `+2.2` mean score & 6-month Breslow ties) satisfy all `CONTRACT.md` preconditions (1024 rows, integer months in `1..72`, `>= 1` death by month 12, `0 < H_ref[0] <= H_ref[1] <= H_ref[2] <= 20`) with fair tolerance (`surv_mae <= 0.025`; oracle achieves `0.00000`).
3. **Read-Only Interface & Small-Fixture Handling (`tests/verify.py:204-215`)**:
   - Verified `make_ro` enforces C-contiguous read-only `float64` arrays, exact NaN mask equality (including fully absent & partially missing rows), and `[-12, 12]` bounds. Note that `restore_readonly_and_mask` uses a small fixture `(64, 16)` / `(24, 16)`, consistent with `environment/smoke.py` (`(48, 16)` / `(10, 16)`) and `CONTRACT.md`'s small-array smoke interface check.
4. **SLA Limits Consistency**: Verified `POOLED_LIMITS` and `REGIME_LIMITS` in `tests/regimes.py` match the `CONTRACT.md` table to the last digit.

---

## Final Recommendation

Zero real defects found. Approve **`ready_for_luna`** with score **95/100**.
