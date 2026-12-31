# Role C Final Gate Adjudication Report — `bme-315-journalofneu-pyhfo-2-0-an-open-sou`

- **Task ID**: `bme-315-journalofneu-pyhfo-2-0-an-open-sou`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`linux/arm64`, CPU-only, `gpus = 0`)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode = sol62_medium_x1`, `round = 0`)
- **Quality Score**: **95 / 100**
- **Verified UTC**: `2026-12-31T12:22:30Z`

---

## 1. Native Harbor 0.28.0 Trial Adjudication (`openai/gpt-6.2-sol`, `medium`)
- **Trial directory**: `bme-sol-bme-315-journalofneu-pyh-r0-a1-1798718835/bme-315-journalofneu-pyhfo-2-0-a__DfwnV3P`
- **Task checksum parity**: `83768767ac6cb41362d6b6f364d747918feac64f0f64c0ee6cc21c30884b59e2` — identical across Harbor `oracle` (`__WHqJc4Y`, `reward = 1.0`, `19/19` checks, `64.13 s`), Harbor `nop` (`__UJHiSHz`, `reward = 0.0`, `4/19` checks, `48.11 s`), and Harbor `codex` `gpt-6.2-sol medium` (`__DfwnV3P`, `reward = 0.0`, `15/19` checks, `174.31 s`).
- **Execution validity**: **VALID** (`exception_info = null`, `reward_valid = true`, `rate_limited = false`, `0` JSON error events in `agent/codex.txt`, `27` shell commands / `78` turns, `7,383` reasoning tokens, `806.6 s` total elapsed).
  - The solver inspected `CONTRACT.md` and all workspace modules, built a full multi-channel spectral-whitening + Gaussian-chirp variable-projection + competing pulse/decay morphology + matched-filter biphasic spike solver (`oscillation_fit.py`), validated it on self-generated synthetic & stress benchmarks, passed `python3 smoke.py`, and benchmarked `pipeline.py` on a 1,920-clip batch (`34.16 s`, `513 MiB` RSS).
  - Passed all `6/6` `integration_and_contract` checks (immutable files, editable prefixes/signatures, no dependency shadowing, read-only/edge/input-sensitivity call graph, exact determinism `max_diff = 0.00e+00`, and `total_time_budget` `174.31 s <= 600 s`).
- **Root cause of genuine `0.0` failure (no task or grader defect)**:
  - `gpt-6.2-sol medium` passed all `6/6` stress regimes and passed the pooled 8,640-clip aggregate SLA (`miss=0.2125<=0.282`, `art=0.1864<=0.199`, `spk=0.1149<=0.355`, `bnd=0.0775<=0.154`, `src=0.1474<=0.288`).
  - It failed strictly on **`artifact_score > 0.185`** in 4 of the 6 standard regimes:
    - `std_01_canonical_ripple`: `artifact_score = 0.2401 > 0.185` (`fp_rate = 0.0656`)
    - `std_02_fast_ripple_chirp`: `artifact_score = 0.1934 > 0.185` (`fp_rate = 0.0375`)
    - `std_03_spike_rich_zone`: `artifact_score = 0.1889 > 0.185` (`fp_rate = 0.0438`)
    - `std_06_line_and_broadband`: `artifact_score = 0.2058 > 0.185` (`fp_rate = 0.0521`)
  - **Fairness verification**: All 6 artifact classes (`A1`–`A5`) and the exact `0.185` standard-regime `artifact_score` RMSE ceiling are explicitly specified in `CONTRACT.md`. The oracle passes all 4 regimes with `18%–42%` headroom (`std_01: 0.1415`, `std_02: 0.1467`, `std_03: 0.1069`, `std_06: 0.1223`). `gpt-6.2-sol medium`'s failure stems purely from genuine biomedical signal-processing difficulty: miscalibration toward permissive false positives (`miss_score` as low as `0.043` on `std_03` at the expense of high-confidence `p` on focal-like artifacts such as sharp-spike ringing, impulsive transients, decaying resonances, and dipole-coupled broadband bursts).

---

## 2. Absolute Final Gate: 2025–2026 Paper + Official Repo + Day-1 Anonymity
- **Paper & repo provenance (`authoring/bme-315-journalofneu-pyhfo-2-0-an-open-sou/`)**:
  - `paper.txt`: exists, `51,518` chars (`52,561` bytes `>= 14,000` chars).
  - `paper.pdf`: exists (`10,407,139` bytes).
  - `upstream-repo/`: exists, verified git `HEAD` `15dcd158ae9e74a17a2a7668055293d4979d1df0`.
  - `PROVENANCE.md`: exists (`3,467` bytes), documents exact 2025 venue (Journal of Neural Engineering, 2025; medRxiv May 2025 full text) and explicit Paper Sections/Figures/Tables ↔ Upstream Repo Files mapping (`src/hfo_app.py`, `src/utils/utils_filter.py`, `src/utils/utils_detector.py`, `src/classifer.py`, `src/hfo_feature.py`, `src/utils/utils_feature.py`), plus repair verification.
- **Zero provenance & Day-1 anonymity scan (`tasks/bme-315-journalofneu-pyhfo-2-0-an-open-sou/`)**:
  - Fresh case-insensitive scan across every file in `tasks/bme-315-journalofneu-pyhfo-2-0-an-open-sou/` found **0 leaks** of paper title, authors, venue, cohorts, DOIs, URLs, commit SHA, or repository name, and **0 leaks** of `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, or domestic mirror URLs.
- **Hardware & Runtime**: `task.toml` specifies `gpus = 0`, `cpus = 2`, `memory_mb = 4096`; offline deterministic CPU execution verified.

---

## 3. Final Decision
**FINALIZED** as `sol62-medium-unsolved-0of1` (`score = 95`, `harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `real_systems_verified = true`, `anonymity_clean = true`, `gpu_required = false`).
