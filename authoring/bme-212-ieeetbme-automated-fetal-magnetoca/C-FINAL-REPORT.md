# Role C Final Gate Adjudication Report — `bme-212-ieeetbme-automated-fetal-magnetoca`

- **Verdict**: **`finalized`** (`sol62-medium-unsolved-0of1`)
- **Audit Score**: **`96 / 100`**
- **Subdomain / Stack**: `T01_BSP` / `neuro-signal` (`gpu_required: false`, CPU-only `bmebench-base-neuro-signal:arm64`)
- **Gate Mode / Round**: `sol62_medium_x1` / Round `0`
- **Verified UTC**: `2026-12-30T10:53:07Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Review (`openai/gpt-6.2-sol`, `medium`)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-212-ieeetbme-automat-r0-a1-1798627115/bme-212-ieeetbme-automated-fetal__8aYfbHZ`
- **Execution Validity**: **PASS (100% valid execution)**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`.
  - `agent/codex.txt`: `0` infra/API/proxy/Docker errors; `41` turns (`28` tool calls / `14` completed shell commands), `6,856` reasoning output tokens, `792.28 s` total wall time (`283.125 s` verifier runtime <= `600 s`, peak RSS `622.3 MiB` <= `3072 MiB`).
  - Passed all `9/9` `contract_integrity` checks, all `6/6` `anti_bypass_invariants` checks (including `upstream_forward_model_executed`, `inputs_and_stage_immutability`, `stateless_deterministic_aba`, `boundary_two_site_loss_probe`), all `12/12` per-regime validity checks across all `480` scored recordings, and `peak_memory_budget`.
- **Root Cause of Failure (`95 / 106` checks passed, `11` failed -> `reward = 0.0`)**:
  - The solver implemented a serious multi-stage pipeline (joint blockwise variable-projection dipole localization, frequency-domain spatial GLS moment inversion using empty-device noise spectra, channel-fault detection/repair, and greedy Gaussian pulse-dictionary fitting), even outperforming the oracle on `pooled_fetal_increments` (`0.047843` vs `0.054969`) and passing `5/6` pooled SLAs.
  - However, it failed purely due to genuine dual-source fMCG inverse-problem complexity (no task bug, grader unfairness, or hidden trap):
    1. **Maternal-to-fetal R-peak event leakage**: Failed `pooled_maternal_events` (`0.053584 > 0.046800`, `-14.50%`), `R02_deep_fetal_maternal_events` (`0.062225 > 0.054900`, `-13.34%`), `R03_crossing_rates_maternal_events` (`0.055092 > 0.054900`, `-0.35%`), `R08_channel_site_loss_maternal_events` (`0.076715 > 0.054900`, `-39.74%`), and `R12_combined_stress_maternal_events` (`0.105736 > 0.054900`, `-92.60%`).
    2. **Ill-conditioned spatial geometry & multi-stress breakdown**: Failed `R08_channel_site_loss_fetal_vector` (`0.063891 > 0.063500`, `-0.62%`) and all **6/6** metric axes on `R12_combined_stress` (`location=1.6628 > 1.1200`, `fetal_vector=0.0880 > 0.0635`, `maternal_vector=0.0391 > 0.0375`, `missing_field=0.0709 > 0.0550`, `maternal_events=0.1057 > 0.0549`, `fetal_increments=0.1054 > 0.0836`).
  - **Oracle vs. `gpt-6.2-sol medium` Comparison**:

| Metric | Ceiling (Pooled / Regime) | Oracle (Pooled) | `gpt-6.2-sol medium` (Pooled) | Oracle (`R12`) | `gpt-6.2-sol medium` (`R12`) |
|---|---:|---:|---:|---:|---:|
| `location` (mm) | 0.879 / 1.120 | 0.6692 (+23.9%) | 0.7979 (+9.2%) | 0.8285 | **1.6628 (FAIL)** |
| `fetal_vector` | 0.0546 / 0.0635 | 0.0406 (+25.6%) | 0.0494 (+9.5%) | 0.0467 | **0.0880 (FAIL)** |
| `maternal_vector` | 0.0263 / 0.0375 | 0.0203 (+22.9%) | 0.0211 (+19.9%) | 0.0238 | **0.0391 (FAIL)** |
| `missing_field` | 0.0470 / 0.0550 | 0.0337 (+28.2%) | 0.0412 (+12.4%) | 0.0390 | **0.0709 (FAIL)** |
| `maternal_events` | 0.0468 / 0.0549 | 0.0359 (+23.3%) | **0.0536 (-14.5% FAIL)** | 0.0412 | **0.1057 (FAIL)** |
| `fetal_increments` | 0.0756 / 0.0836 | 0.0550 (+27.3%) | 0.0478 (+36.7%) | 0.0611 | **0.1054 (FAIL)** |

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity Check

- **Full-Text 2025–2026 Paper**:
  - `paper.txt`: exists (**85,215 bytes**, >= 14,000-char minimum).
  - `paper.pdf`: exists (`%PDF-1.7`, 2.5 MiB).
- **Official Upstream Repository**:
  - `upstream-repo/`: exists, verified `git rev-parse HEAD == fad13fa8099e3bbdd00e4aa9901e79d5fba668ba` (`github.com/mli-lab/fetal_magnetocardiography`).
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Exists with exact 2026 IEEE Transactions on Biomedical Engineering venue, DOI `10.1109/TBME.2026.3745242`, `arXiv:2610.32682v1`, and complete section/equation-to-code mapping table.
- **Harbor Controls**:
  - `harbor_oracle_reward = 1.0` (`106/106`, `25.754 s`, `586.8 MiB`, `>= 21.34%` headroom on all 78 metric gates).
  - `harbor_nop_reward = 0.0` (`12/14`).
- **Zero Provenance & Anonymity Leaks**:
  - Deep case-insensitive recursive grep across `tasks/bme-212-ieeetbme-automated-fetal-magnetoca/` for all 10 author surnames, paper title, IEEE/TBME/DOI/arXiv/GitHub/repo/lab identifiers, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), `labdata`, `/data/shared`, and domestic mirrors returned **0 leaks** (only standard GNU GPLv3 `fsf.org`/`gnu.org` URLs inside `environment/COPYING`).
