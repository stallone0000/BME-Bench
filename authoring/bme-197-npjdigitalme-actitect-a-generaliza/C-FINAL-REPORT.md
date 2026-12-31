# Role C Final Gate Adjudication Report — `bme-197-npjdigitalme-actitect-a-generaliza`

- **Task ID**: `bme-197-npjdigitalme-actitect-a-generaliza`
- **Subdomain / Stack**: `T08_BSWS` / `neuro-signal` (`gpus = 0`, CPU-only)
- **Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode = sol62_medium_x1`, `round = 0`)
- **Final Score**: **96 / 100**

---

## 1. Native Harbor 0.28.0 `gpt-6.2-sol medium` Trial Adjudication — **VALID `0/1` FAILURE**

Inspected trial `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-197-npjdigitalme-act-r0-a1-1798619050/bme-197-npjdigitalme-actitect-a__aTGqsC9` (`result.json`, `trial.log`, `verifier/results.json`, `agent/codex.txt`, `agent/trajectory.json`):

- **Execution Validity**: Clean end-to-end execution with `exception_info: null`, `rate_limited: false`, `reward_valid: true`, `reward: 0.0`, and identical `task_checksum` (`be66224c3e34a6248d30fb857802a5a7622e2e7aa571d2f079a7184c2c2b2583`) matching both the native Harbor oracle (`1.0`, finished `2026-12-30T08:12:32Z`) and nop (`0.0`, finished `2026-12-30T08:13:01Z`) receipts after the latest task modification (`2026-12-30T08:07:13Z`).
- **Genuine Solver Effort**: `gpt-6.2-sol` (`codex 0.180.0`, `reasoning_effort=medium`) ran for `1123.12 s` across 180 turns / 130 real in-container shell commands (`4,776,270` input tokens, `41,125` output tokens / `19,230` reasoning tokens), writing and synthetically benchmarking custom implementations in `/workspace/wrist/calibration.py` and `/workspace/wrist/resampling.py`.
- **Verifier Breakdown (`53/69` checks passed, `16` failed)**:
  - **Passed**: `integrity_and_interface` (`2/2`), `calibration_physical_invariants` (`24/24`, max probe error `0.116–0.412 mg <= 4.0 mg`), `reconstruction_physical_invariants` (`24/24`, pre-filter mean error `3.85–4.42 mg <= 10.0 mg`), `determinism_and_statelessness` (`1/1`), `resource_budget` (`1/1`, `48.491 s <= 580 s`, `1230.16 MiB <= 3072 MiB`), and pooled + all-12-regime `extent_pct` (`0.3291% <= 0.43%`, `+23.5%` headroom).
  - **Failed (Genuine Biomedical Signal-Processing Complexity)**: Missed 4/5 pooled SLAs and 12/12 regime SLAs due to insufficient active-burst waveform fidelity, irregular-sampling/spline-inversion bias, residual drifting narrowband bed leakage, and quiet-interval noise floor:

| Metric | Oracle | `gpt-6.2-sol` (medium) | Pooled Limit | Oracle Headroom | Solver Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `quiet_mg` | `1.9644` | `2.9011` | `2.48` | `+20.8%` | `-17.0%` (FAIL) |
| `active_mg` | `4.7953` | `8.1702` | `6.00` | `+20.1%` | `-36.2%` (FAIL) |
| `detail_mg` | `2.5511` | `5.2877` | `3.25` | `+21.5%` | `-62.7%` (FAIL) |
| `energy_mg` | `0.3697` | `0.5484` | `0.47` | `+21.3%` | `-16.7%` (FAIL) |
| `extent_pct` | `0.3113` | `0.3291` | `0.43` | `+27.6%` | `+23.5%` (PASS) |

- **Fairness Confirmation**: Every physical assumption (`16`-tap causal bed model with `[1, u(t)]` strap+gravity coupling and smooth contact strength `s(t)`, not-a-knot cubic spline off-grid sampling, `±8 g` / `1/4096 g` ADC quantization, and exact scoring definitions) matches `environment/CONTRACT.md` without hidden traps. The solver's deficit (largest on `07_drifting_narrowband_bed` at `10.84 mg` active / `6.42 mg` detail and `04_severe_packet_gaps` at `9.18 mg` active / `6.13 mg` detail) stems purely from its algorithmic choices (2-pass bed/gravity alternation without round-trip spline residual correction or dual-window active/quiet spectral shrinkage).

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity — **PASS**

- **`paper.pdf`**: Verified (`12,505,095` bytes, 37 pages, SHA-256 `ef37261f05197a7d313b33e0c0eb4e60c9920376a130dffb8381754fadad26cd`).
- **`paper.txt`**: Verified (`117,889` bytes >= 14,000 chars, SHA-256 `79d28aecd98b991637b2cb720a3f91c62368d9fa400eccfa19804e3c6ffccd05`).
- **`upstream-repo/`**: Verified pinned git HEAD `a088d8e97ac324c40755c8c28fa7a7227664c7f5`, substantively integrated on the SHA-256-protected critical path (`wrist/filter.py`, `movements.py`, `local_.py`, `utils.py`, `pipeline.py`).
- **`PROVENANCE.md`**: Verified exact 2026 *npj Digital Medicine* venue (`10.1038/s41746-026-02738-8`, arXiv `2511.05221v3`) and full paper-sections/equations ↔ upstream-repo traceability table.
- **Zero Provenance & Anonymity Leaks in `tasks/bme-197-npjdigitalme-actitect-a-generaliza/`**: Re-scanned all 19 files across `instruction.md`, `task.toml`, `environment/`, `solution/`, and `tests/`. Zero matches for paper title, authors, venue, DOI, arXiv, URLs, usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), host/group/paths (`spark-7873`, `labdata`, `/data/shared`), or domestic mirrors. `environment/LICENSE` is clean generic PolyForm Noncommercial 1.0.0 text.

---

## 3. Verdict

Finalized as **`sol62-medium-unsolved-0of1`** (`status = "finalized"`, `score = 96`, `gpu_required = false`). Written `C-FINAL-DGX.json` and `C-FINAL-REPORT.md`.
