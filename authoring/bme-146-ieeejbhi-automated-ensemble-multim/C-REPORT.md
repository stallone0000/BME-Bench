# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-146-ieeejbhi-automated-ensemble-multim` (Round 2)

**Verdict**: **APPROVE (`ready_for_luna`)**
**Audit Score**: **96 / 100**
**Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper + Official Repo Grounding (IRON LAW)

| Check | Result | Verified Evidence |
| --- | --- | --- |
| Publication year in `{2025, 2026}` | **PASS** | `seed_spec.json`: `pub_year = 2025`, `venue = "IEEE JBHI"`, `doi = "10.1109/jbhi.2025.3530156"`. |
| `paper.txt` exists (`>= 14,000` chars) | **PASS** | `authoring/bme-146-ieeejbhi-automated-ensemble-multim/paper.txt` exists (`59,132` bytes). |
| `paper.pdf` valid PDF | **PASS** | `pdfinfo` confirms valid PDF 1.5, 24 pages, `1,283,176` bytes (`arXiv:2407.18227v1`). |
| `PROVENANCE.md` concrete mechanism map | **PASS** | Maps Methods/Figs. 2–5/Tables 1–2 & S.1–S.5 directly to upstream files (`src/models.py`, `src/late_fusion/late_fusion.py`, `src/early_fusion/early_fusion_predict_prob.py`, `src/joint_fusion/joint_fusion_predict_prob.py`, `src/utils/ensemble.py`, `src/interpretability_vision.py`, `PAD-UFES/preprocess.py`) and transparently notes Round 2 extensions. |
| `upstream-repo/` exact `head_sha` | **PASS** | `git -C upstream-repo rev-parse HEAD` == `14533018dff0ef12f94dd0117666271f74a25fa5` (exact match to `seed_spec.json`). |
| Substantive critical-path integration | **PASS** | Direct inspection confirms `environment/src/models.py` (`BaseClassifier`, `Classifier`, `ImageTabularClassifier` with 32-unit ReLU/Dropout and `[hidden_state, tabular_data]` joint concat), `environment/src/panel.py` (`late_fusion_predict_prob`, 5-member `Panel`), `environment/src/ensemble.py` (`search_weights`), and `environment/src/interpretability_vision.py` (`IntegratedGradientsWrapperJoint`, `IntegratedGradientsWrapperVision`) execute on the critical path; native PyTorch forward hooks enforce execution (`>= 72` calls/head in reviews, `>= 36` camera/head and `>= 864` chart calls in shifts); Role B's `ctrl2_standalone_bypass` fails `0.0` (25/62, failing `integrity_and_hooks` + 5 other families). |

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Provenance & Leak Scan (`tasks/bme-146-ieeejbhi-automated-ensemble-multim/`)**: Exhaustive case-insensitive regex scan for paper title, authors (`imrie`, `denner`, `brunschwig`, `maier-hein`, `schaar`), repo/method name (`autoprognosis`), venue (`jbhi`), DOI (`10.1109`), arXiv/bioRxiv IDs (`2407.18227`), GitHub/GitLab URLs, dataset identifier (`PAD-UFES`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, and mirror URLs returned **0 matches**.
- **`environment/LICENSE`**: Clean generic Apache 2.0 template (`Copyright [yyyy] [name of copyright owner]`), zero upstream attribution leak.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T11_BHI"`, no `[verifier.environment]` block.
- **Public SHA-256 Digest Match**: All 11 public files in `tasks/bme-146-ieeejbhi-automated-ensemble-multim/` match `PUBLIC-HANDOFF.md` bit-for-bit, and frozen hashes (`src/models.py`, `src/panel.py`, `src/review.py`) match `FROZEN_SHA256` in `tests/grader.py`.
- **Workspace & Docker Hygiene**: Zero symlinks, zero control artifacts, zero `__pycache__` inside `tasks/bme-146-ieeejbhi-automated-ensemble-multim/`, and no stray `bme-146` verification Docker images left behind.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Grounded in multimodal dermatological lesion triage combining 6-class diagnosis (`M = {1, 2, 4}` malignant vs `B = {0, 3, 5}` benign), RGB log-optical-density images `(3, H, W)` (`H = W in {16, 18, 20}`), 27-dimensional clinical charts (scaled age, 14 anatomical sites, 6 `(false, true)` symptom pairs with `(0, 0)` unknown handling), and a frozen 5-member PyTorch multimodal ensemble (`chart`, `photo`, `early`, `joint`, `late`).
- **Four Coupled Systems Challenges**:
  1. Static strictly convex L2-regularized simplex calibration (`L(w)`, FW gap `<= 1e-7`).
  2. Exact analytical baseline-referenced chart-first (`2t - t^2`) path integration over two-stage piecewise-linear/quadratic ReLU multimodal networks (`<= 2e-7` entry & completeness error).
  3. Irreversible sparse review design (`k = 19`, `max_weight = 0.095`) conserving 7-node sequential Bayesian routing probabilities (`<= 1e-6`) and 5 nonlinear central moment / 62 cross-modal covariance channels across 12 stress regimes.
  4. Strictly causal 24-day triage shifts under delayed biopsy feedback (`lag in {1, 2, 4}`), non-stationary camera/chart/prevalence drift, hard malignant escalation (`>= 0.08`), and a 5-day coupled service capacity calendar (`load[t] <= 42` for `t = 0..28`).
- **Container & Offline Determinism**: `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, enforces `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU, stays well within `<= 3 GiB` combined RSS (`2428.74 MiB <= 3072 MiB`), and finishes in `28.042s` (`<= 580s` wall limit / `600s` verifier timeout).

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit

- **No Shortcuts / No Recipe Leaks**: `environment/CONTRACT.md` specifies exact inputs, units, coordinate order, mathematical definitions, formulas, tie-breaks, boundary cases, and thresholds without leaking solver recipes (no Schur-complement exchange, epigraph minimax polishing, Fixed-Share Bayesian experts, RAPS, or ACI implementation details).
- **Solution Integrity**: Inspected `solution/solve.sh`, `calibration.py`, `design.py`, `explain.py`, and `session.py`. Clean, self-contained implementations with zero reads of `/tests/`, zero monkey-patching, and strict adherence to causality and frozen module integrity.
- **Oracle Headroom**: Verified directly from the Harbor oracle receipt (`results.json`): every single one of the 20 continuous SLAs achieves `>= 15%` headroom (minimum **`+15.25%`** on Part 4 every-regime omission days 0–23 `0.09661 <= 0.114`; `+33.87%` to `+38.78%` across all 10 Part 3 channels; `+24.21%` to `+31.77%` across all other Part 4 metrics). Zero flaky host-load microbenchmarks.
- **Wrong-Control Discrimination (all 5 controls ran after final `tests/workloads.py` edit)**:
  - `ctrl1_nop`: **0.0** (26/62, fails 5 families)
  - `ctrl2_standalone_bypass`: **0.0** (25/62, fails 6 families including `integrity_and_hooks`)
  - `ctrl3_decoupled_static`: **0.0** (34/62, fails 4 families)
  - `ctrl4_strong_competent_baseline`: **0.0** (50/62) — inspected `ctrl4_strong_baseline_ensemble.py` and verified it is a genuinely competent baseline (exact Part 1 + exact curved Part 2 + root-only sparse cubature with exact 7-node routing constraints + calendar-clamped EWMA conformal Part 4 with hard escalation), passing all integrity, Part 1, Part 2, Part 4 hard constraints, and causality checks, yet failing decisively on `part3_sequential_review` (10/14 failed, all 5 pooled & every-regime channels) and `part4_causal_shifts_performance` (2/10 failed: pooled omission 0–23 `0.1099 > 0.095` and worst-regime omission 0–23 `0.1304 > 0.114`).
  - `ctrl5_r1_winner_strategy`: **0.0** (36/62, fails `part2_attribution_exactness`, `part3_sequential_review`, `part4_causal_shifts_hard_constraints`, and `part4_causal_shifts_performance`), proving Round 1's winning strategy is decisively blocked in Round 2.

---

## 5. Native Harbor 0.28.0 Receipts Verification

Verified directly on disk (all `tasks/` files frozen at `2026-12-30 11:39:42 +0800`, preceding both Harbor runs):

| Run | Artifact Directory | Timestamps (UTC) | `reward.txt` | `exception_info` | `results.json` | Runtime / RSS |
| --- | --- | --- | ---: | --- | --- | --- |
| **Oracle** | `synth/b-verify-jobs/bme-146-ieeejbhi-automated-ensemble-multim-oracle/bme-146-ieeejbhi-automated-ensem__ybPpnTf` | `03:39:55Z` – `03:40:46Z` | **`1.0`** | `null` | **62 / 62 passed** (7/7 families) | `28.042s` / `2428.74 MiB` |
| **Nop** | `synth/b-verify-jobs/bme-146-ieeejbhi-automated-ensemble-multim-nop/bme-146-ieeejbhi-automated-ensem__XQcXGeg` | `03:40:55Z` – `03:41:45Z` | **`0.0`** | `null` | **26 / 62 passed** (36 failed across 5 families) | `31.214s` / `2430.39 MiB` |

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Part 2 Curved Path Integration & ReLU Zero-Derivative Rule (`tests/reference.py` `explain_exact` vs `CONTRACT.md`)**: Confirmed exact piecewise-linear camera intervals + quadratic hidden pre-activation root solving for `u(t) = (x0 + t dx, c0 + (2t - t^2) dc)`, strict `> 0.0` midpoint activity (assigning `0` derivative at zero and along identically zero segments), channel-row-column pixel flattening, and `grader.py` evaluating `explain_exact` at the candidate's returned `w` as specified.
2. **Part 3 Seven-Node Sequential Bayesian Review (`tests/reference.py` `score_part3_lesion` vs `CONTRACT.md`)**: Confirmed evaluation at unique Part 1 optimum `w*`, exact reader likelihoods `f(r)` and `f(d)`, joint routing check `abs(p @ L - v @ L) <= 1e-6`, stable sort (`mergesort`) for `knot[1..5]`, smooth exceedance bandwidth `h = max(1e-4, 0.08 * s_r)`, nonlinear central moment residuals centered at `m_u = u @ Zs`, and all 62 cross-modal covariance entries (48 Spatial×Chart + 14 Risk×Evidence), with all 10 pooled & every-regime ceilings matching `CONTRACT.md` verbatim.
3. **Part 4 Shared Service Calendar, Retrospective `F`, and Strict Prefix Causality (`tests/reference.py` `score_part4_shift` & `tests/grader.py` Pass 2 vs `CONTRACT.md`)**: Confirmed `n[e] >= 8`, `400 <= sum(n) <= 432`, escalation rule `>= 0.08` on chart or final malignant mass, exact integer ceiling formula `loads[t] = nt + (n1+2)//3 + (c3+1)//2 + (m5+2)//3 <= 42` for `t = 0..28`, 6×4-day block retrospective comparator `F`, exact `omission` weighting (`s_i = 1 + h_i`, `+4*h_i` malignant-disjoint penalty), all 5 short-shift specs, and Pass 2 prefix causality (`lag=2 T=11`, `lag=4 T=13`) corrupting unacquired images, flipping unreleased pending biopsy labels (`d > cut_day - lag`), and scrambling future days with bit-exact equality verification.

No defects found. Approved for `ready_for_luna`.
