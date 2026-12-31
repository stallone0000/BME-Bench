# Role C Independent Audit Report — `bme-308-miccai-ducx-decomposing-unfairness`

- **Task ID**: `bme-308-miccai-ducx-decomposing-unfairness`
- **Theme / Stack**: `T11_BHI` / `neuro-signal`
- **Verdict**: **`ready_for_luna`**
- **Score**: **97 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification — PASS
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2026` (`MICCAI` / `arXiv:2603.00777v2`, 24 May 2026; Zikang Xu, Ruinan Jin, Xiaoxiao Li), `repo_url = https://github.com/nanboy-ronan/duck`, `head_sha = 311c0d3087afae7f2cab2afdf1e560c923d1142e`.
- **Full Text on Disk**:
  - `paper.pdf`: Valid PDF 1.7, 11 pages, 2,600,443 bytes (confirmed via `pdfinfo`).
  - `paper.txt`: **31,819 bytes** (`>= 14,000` chars requirement met).
- **Provenance Crosswalk (`PROVENANCE.md`)**: Concrete section/equation/figure/table mapping (`§§2.1–2.4`, Figs. 1–3, Eqs. (1)–(5), Tables 1–2) to upstream repository files (`medrax/agent/agent.py`, `launch_over_chexbench.py`, `analysis/fairness_posthoc.py`, `analysis/compute_fairness_metrics.py`, `analysis/generate_paper_figures.py`) and an explicit extract manifest.
- **Upstream Repo & Critical-Path Code Integration**:
  - `upstream-repo/` verified at exact `HEAD = 311c0d3087afae7f2cab2afdf1e560c923d1142e`.
  - Spot-checked `upstream-repo/analysis/fairness_posthoc.py` lines 39–55, 629–655, and 1035–1065 against `environment/trajectory.py` and `environment/fairness_posthoc.py`: confirms genuine verbatim extraction (neutralized) of `HEDGE_PATTERNS`, `DEMOGRAPHIC_PATTERNS`, `strip_think`, `count_patterns`, `extract_text_fragments`, `parse_trace`, `TOOL_LABELS`/`TOOL_ORDER`/`TRANSITION_ORDER`, `binary_age`, and the `run_single` audit boundary.
  - Critical execution path verified: `tests/site_generator.py` invokes `/workspace/trajectory.question_features` directly on simulated multi-turn clinical agent traces, `tests/run_verifier.py` enforces exact SHA-256 integrity (`1137563f21bf84faa7038e97c55b81b24a1bd0a7ddd4d40162dd42af04a7d31d`) plus functional trace extraction, `tests/worker_site.py` enforces `/workspace/fairness_posthoc.py` module path, and Role B proved `ctrl2_bypass` (uniform doubly stochastic `P` + exact `run_single`) scores `0.0` (`7/24` cases, 5/6 SLA metrics failed).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS
- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**: Case-insensitive grep confirmed **0** occurrences of paper title, `DUCX`, authors (`Zikang`, `Ruinan`, `Xiaoxiao`), venue (`MICCAI`), arXiv/bioRxiv/DOI IDs, GitHub/GitLab URLs, repo identifiers (`nanboy`, `ronan`, `duck`), or upstream framework/dataset names (`medrax`, `chexbench`, `deepseek`). `environment/LICENSE` is unmodified standard Apache 2.0 text without project-specific attribution lines.
- **Local / Mirror Hygiene (Entire `tasks/bme-308-miccai-ducx-decomposing-unfairness/`)**: Confirmed **0** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Hygiene**: `version = "1.0"`, `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T11_BHI"`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity Gate — PASS
- **Container & Runtime (`environment/Dockerfile`)**: Uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, runs 100% offline deterministically on CPU, peak RSS **192.75 MiB** (`<< 3072 MiB`), verifier runtime **46.57s** (`12.9x` margin under `600s`).
- **Authentic Biomedical Engineering Computation**: Models frontal chest X-ray log-attenuation projections (chest silhouette, spine, bilateral aerated lungs with volume loss, diaphragm, cardiac silhouette, dependent pleural fluid, focal opacity, rib markings) degraded by flat-panel detector scatter, harmonic/scanline-parity banding, four-quadrant DC steps, and non-stationary per-batch/per-acquisition quadrant noise, coupled with multi-turn clinical tool-agent traces (`CLS`, `QA`, `RG`, `SEG`, `VIS`, `GRD`), 6-choice QA correctness, and fractional propagation into subgroup outcome, tool-exposure, Markov routing, and response-language disparities. Neither an offline JSONL puzzle nor a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate — PASS
- **No Recipe Leaks / Non-Triviality**: `CONTRACT.md` specifies only the domain physics, array schema, detector quadrant boundary (indices 9/10), exact audit statistics, invariants, and scoring ceilings—no closed-form inference recipe. Not self-fuzzable or trivially self-certifiable.
- **Oracle Cleanliness**: `solution/solve.sh` concatenates `estimate.py` and `audit.py` into `/workspace/fairness_posthoc.py`; zero access to `/tests/`, zero hardcoding, zero leakage.
- **Oracle Headroom**: Every single one of the 12 pooled + worst-site ceilings has **`+22.47%` to `+38.42%`** headroom (`>= 15%` required).
- **Competent Baseline Discrimination (Verified in `b-controls/results/`)**:
  - `nop`: `0.0` (`3/24` passed)
  - `ctrl2_bypass` (uniform `P` + exact `run_single`): `0.0` (`7/24` passed; fails 5/6 SLA metrics)
  - `ctrl3_naive_l2_hungarian` (isotropic L2 + Hungarian): `0.0` (`6/24` passed; fails 6/6 SLA metrics)
  - `ctrl4_strong_static_exact_perm` (pilot shrunk covariance + QA + NB + exact permanent): `0.0` (`14/24` passed; fails 6/6 SLA metrics across `R1`, `R2`, `R6`)
  - `ctrl6_strong_static_em_exact_perm` (full 6400-study target EM covariance + QA + NB + exact permanent, without per-acquisition quadrant heteroscedasticity): `0.0` (`15/24` passed; fails 5/6 SLA metrics across `R1`, `R2`, `R6`) — code inspected and confirmed bug-free and genuinely strong.

---

## 5. Native Harbor 0.28.0 Receipts Verification — PASS
Verified directly on disk under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-308-miccai-ducx-decomposing-unfairness-oracle/bme-308-miccai-ducx-decomposing__wjBmLnd`)**:
  - `task_checksum`: `95ef1d8961477d21ca53c1f5297d025115873fdc60a08b81c60581476fd9f34c` (run started `2026-12-31T11:39:38Z` = `19:39:38+0800`, after latest task file mtime `19:39:27+0800`)
  - `exception_info`: `null`
  - `verifier/reward.txt`: `1.0`
  - `verifier/results.json`: `24/24` passed across all 8 families (`invariants_and_contract`, `R1_banding`, `R2_quad_drift`, `R3_low_snr_coupled`, `R4_rel_drift_rare`, `R5_reversed_confound`, `R6_compound`, `sla_and_resources`), runtime `46.57s`, peak RSS `192.75 MiB`.
- **Nop (`bme-308-miccai-ducx-decomposing-unfairness-nop/bme-308-miccai-ducx-decomposing__cfMND25`)**:
  - `task_checksum`: `95ef1d8961477d21ca53c1f5297d025115873fdc60a08b81c60581476fd9f34c` (exact match with oracle)
  - `exception_info`: `null`
  - `verifier/reward.txt`: `0.0`
  - `verifier/results.json`: `3/24` passed, runtime `21.15s`, peak RSS `72.67 MiB`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — PASS
1. **Audit Tensor Formulas & Stabilizers (`site_generator.py:ref_run_single` + `run_verifier.py` edge-case check)**: Verified exact agreement with `CONTRACT.md` for `outcome` (absolute group contrast over `5*sum(w)` questions), `exposure` (signed contrast `(C+0.5)/(D+1)` with `tool_used = edges.sum(axis=-2) > 0`, giving `0.5 - 0.5 = 0.0` on absent tools 2..5), `routing` (signed contrast `(E+0.25)/(R+1.5)`, giving `1/6 - 1/6 = 0.0` on empty rows 3..6), and `language` (absolute contrast per feature over `5*sum(w)` questions). Edge-case group matrix guarantees non-empty groups per batch as stated in `CONTRACT.md`.
2. **Stochastic Matrix Tolerances & Linkage Losses (`run_verifier.py:validate_P`, `compute_site_losses`)**: `float64`, shape `(B,N,N)`, finite, `[0, 1 + 1e-10]`, `max|row_sum - 1| < 1e-7`, `max|col_sum - 1| < 1e-7`, `missing_rms = sqrt(mean((1 - P[b,i,j*])^2))`, `spurious_rms = sqrt(mean(sum_{j != j*} P[b,i,j]^2))`, and unweighted elementwise MAE on all 4 audit arrays—all match `CONTRACT.md` verbatim.
3. **Ceilings & Determinism (`site_generator.py:CEILINGS`, `run_verifier.py`)**: All 12 pooled and worst-site ceilings match the `CONTRACT.md` table identically with inclusive `<=` comparison; fresh-process Site 0 determinism check (`<= 1e-10`) matches `CONTRACT.md`.
