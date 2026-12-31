# Role C Final Gate Adjudication Report — `bme-285-journalofneu-realm-retrospective-e`

**Decision**: `finalized` | **Difficulty Label**: `sol62-medium-unsolved-0of1` | **Score**: `96 / 100` | **Round**: `0`

---

## 1. Native Harbor 0.28.0 Difficulty Gate (`gpt-6.2-sol medium`, Round 0)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-285-journalofneu-rea-r0-a1-1798709961/bme-285-journalofneu-realm-retro__Y27iRpn`
- **Task Checksum Parity**: `1a4c149d25a154bbad79cc7f4566c881f861914b71e46b1e28558092b19835df` — identical across Harbor `oracle` (`1.0`), Harbor `nop` (`0.0`), and Harbor `gpt-6.2-sol medium` (`0.0`).
- **Execution Validity**: **100% valid execution**.
  - `exception_info = null`, `reward_valid = true`, `rate_limited = false`.
  - Solver ran cleanly inside Docker for ~6.5 min (`agent_execution`: `09:39:30Z`–`09:46:03Z`, 13 bash commands / 28 tool calls / 5 file changes, 836,160 input tokens, 14,097 output tokens), implemented both `Recovery` (`core/encoder.py`) and `Readout` (`core/probe.py`), verified immutable prefix boundaries and `smoke.py`, and built its own synthetic 500-tick diagnostic harness (`/tmp/field_check.py`).
  - Verifier completed cleanly in `298.605 s` (`<= 600 s` timeout) with total peak RSS `2064.02 MiB` (`<= 3072 MiB` limit).
- **Root Cause of Failure (`95 / 99` passed, `4` failed, `reward = 0.0`)**:
  - Passed all integrity/anti-bypass (`F0`: 5/5), causality/determinism/boundary (`F1`: 3/3), Regimes 1/2/4/5 (`F2`, `F3`, `F5`, `F6`: 14/14 each), and 5 of 6 pooled metrics (`missing_error = 0.2953 <= 0.320`, `live_error = 0.2596 <= 0.285`, `feature_loss = 0.01271 <= 0.0133`, `motor_error = 0.1825 <= 0.238`, `change_error = 0.02747 <= 0.0280`).
  - Failed **4 checks**, all on `slow_error` (cursor hold/slow-movement stability for `||V|| <= 0.75`):
    - `F4_regime3_common_ref_and_transients / session_05_slow_error`: `0.164204 > 0.151000` (`-8.74%`)
    - `F7_regime6_compound_adversarial / session_10_slow_error`: `0.169369 > 0.151000` (`-12.16%`)
    - `F7_regime6_compound_adversarial / session_11_slow_error`: `0.170415 > 0.151000` (`-12.86%`)
    - `F8_pooled_sla_and_resources / pooled_slow_error`: `0.132062 > 0.122500` (`-7.81%`)
  - **Genuine Biomedical Signal/Control Complexity (Zero Task or Grader Bugs)**:
    - `instruction.md` and `CONTRACT.md` explicitly highlight hold stability (*"Overcorrecting them can erase real movement or create motion during a hold"*), define `slow_error` (`RMS of E over ||V|| <= 0.75`), specify speed modulation and all 8 degradation mechanisms (including time-varying sensitivity/gain, common-reference pickup, and transients), and publish the exact unrounded inclusive caps (`0.1225` pooled / `0.151` session).
    - The solver modeled acquisition faults with an additive-only linear Kalman filter (no multiplicative time-varying contact gain tracking) and used a linear temporal-kernel Ridge velocity readout with only a bounded linear gain tweak (capped at `[-0.45, 0.25]`), omitting explicit speed-modulated hold suppression and velocity-increment integration. Under heavy common-reference pickup, impulsive transients, and compound adversarial faults (Regimes 3 & 6), residual field artifacts leaked through the readout and induced spurious hold motion.
    - By contrast, the clean causal oracle achieves `slow_error = 0.102760` pooled (`+16.11%` headroom) and `0.116886` worst-session (`+22.59%` headroom), with `+16.1%` to `+22.8%` pooled headroom across all 6 metrics.

---

## 2. Absolute Final Gate — Full-Text 2025–2026 Paper, Official Repo & Day-1 Anonymity

- **Full-Text 2026 Paper**:
  - `authoring/bme-285-journalofneu-realm-retrospective-e/paper.txt`: **165,599 chars** (`>= 14,000` required).
  - `authoring/bme-285-journalofneu-realm-retrospective-e/paper.pdf`: **3,956,396 bytes** (46 pages, *Journal of Neural Engineering* 2026, DOI `10.1088/1741-2552/aec6de`).
- **Official Repo & Provenance**:
  - `authoring/bme-285-journalofneu-realm-retrospective-e/upstream-repo/`: verified `HEAD = 878173639e67f17b57d4dc0ab059297160b9796a` (`https://github.com/percyance/realm`).
  - `authoring/bme-285-journalofneu-realm-retrospective-e/PROVENANCE.md`: verified exact 2026 venue citation and concrete section/equation-to-file mapping (`§2.1`–`§5`, equations `(1)`–`(18)` ↔ `models/layers.py`, `models/encoder.py`, `scripts/eval_labelfree.py`, `checkpoints/realm_makin.pt`), with bit-exact 4,857,365-parameter causal Mamba-2 student encoder (`environment/student.f32`) on the scoring critical path.
- **Day-1 Anonymity & Hygiene (`tasks/bme-285-journalofneu-realm-retrospective-e/`)**:
  - Zero provenance leaks (paper title, authors, venue, DOI, arXiv/GitHub URLs, dataset names) across all task files.
  - Zero anonymity/infrastructure leaks (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirrors).
  - Zero symlinks and zero stray hidden files inside `tasks/bme-285-journalofneu-realm-retrospective-e/`.
  - `gpu_required = false` (`task.toml`: `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, offline CPU execution).

---

## 3. Native Harbor 0.28.0 Baseline Receipts Summary

| Run | Reward | Valid | Exception | Hidden Cases | Elapsed | Peak RSS |
|---|---:|---|---|---:|---:|---:|
| Harbor `oracle` | **1.0** | `true` | `null` | **99 / 99** | `38.12 s` | `1810.84 MiB` |
| Harbor `nop` | **0.0** | `true` | `null` | **20 / 99** | `20.94 s` | `1802.41 MiB` |
| Harbor `gpt-6.2-sol medium` (R0) | **0.0** | `true` | `null` | **95 / 99** | `298.61 s` | `2064.02 MiB` |

Task `bme-285-journalofneu-realm-retrospective-e` is **finalized** as `sol62-medium-unsolved-0of1`.
