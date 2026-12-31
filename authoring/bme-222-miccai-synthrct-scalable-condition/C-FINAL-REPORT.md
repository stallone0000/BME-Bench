# Role C Final Gate Adjudication Report — `bme-222-miccai-synthrct-scalable-condition`

- **Task ID**: `bme-222-miccai-synthrct-scalable-condition`
- **Subdomain / Stack**: `T10_TDST` / `physics-robotics` (`gpu_required: false`, offline 2-thread CPU)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode: sol62_medium_x1`, `round: 0`)
- **Final Score**: **`96 / 100`**

---

## 1. Native Harbor 0.28.0 Difficulty Gate Audit (`gpt-6.2-sol medium`, Round 0)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-222-miccai-synthrct--r0-a1-1798695952/bme-222-miccai-synthrct-scalable__D9brupi`
- **Execution Validity**: **VALID**
  - `result.json`: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`.
  - `task_checksum`: `be43d913e032da7d117938051649903977b0286845e3cca106db51e925cf445c` (exact match across `oracle`, `nop`, and `gpt-6.2-sol medium`).
  - `agent/codex.txt`: Zero infrastructure/Docker/proxy/API errors; 116 completed items, 35 completed bash command executions (70 command events), 11,911 reasoning output tokens (29,179 total output tokens), 1,118.11 s total elapsed (~886 s agent execution + 205.12 s verifier execution vs 600 s verifier timeout, peak RSS 758.9 MiB vs 3,072 MiB limit).
  - Solver genuinely inspected `CONTRACT.md`, `fusion.py`, `pipeline.py`, `transform.py`, and `smoke.py`, built local synthetic validation suites (`/tmp/check_fusion.py`, `/tmp/check_quadratic.py`), iterated through 9+ candidate calibration/GP-fusion formulations, passed `smoke.py`, and explicitly noted in its closing summary that its own sparse noisy synthetic check still exceeded the volume-change and axial-transition limits.
- **Verifier Outcome (`verifier/results.json`)**: **`46 / 50` passed, `4 / 50` failed (`reward = 0.0`)**
  - Passed **8 / 8** `integrity_and_antibypass` checks (static SHA-256 hashes, `antibypass_probe` with `response_ratio = 1.0446 >= 0.08`, `determinism_no_state_leak = 0.0`, zero Python/OS stdout leakage).
  - Passed **2 / 2** `boundary_and_stability` checks (`zero_field_stability`, `memory_budget_3gib`).
  - Passed **10 / 12** per-regime SLAs (`R01–R05`, `R07–R11`), `pooled_landmark` (`0.054784 <= 0.0695`, +21.17%), and `pooled_ct` (`4.824079 <= 5.8`, +16.83%).
  - **Genuine Algorithmic Failures (4 checks)**:
    1. `R06_coherent_slab_artifacts_regime_sla`: `logvol = 0.015032 > 0.0108` (+39.2% over ceiling; localized spatially coherent slab artifact blobs caused Jacobian volume distortion).
    2. `R12_combined_adversarial_regime_sla`: `landmark = 0.092743 > 0.0845` (+9.8% over ceiling under combined drift, crop-face scatter, coherent artifacts, 14% navigator outliers, and extrapolation).
    3. `pooled_logvol`: `0.009132 > 0.00855` (-6.80% headroom; oracle `0.005628` [+34.17%], blind Role B solver `0.00695` [+18.8%]).
    4. `pooled_transition`: `0.019525 > 0.019` (-2.76% headroom; oracle `0.014150` [+25.53%], blind Role B solver `0.01168` [+38.5%]).
- **Fairness Confirmation**: No task bug, verifier flaw, or hidden trap. Both Role A's oracle (`50/50`, `16.51 s`, pooled headroom `+20.91%` to `+40.95%`) and Role B's independent blind solver (`50/50`, pooled headroom `+18.8%` to `+50.8%`) satisfy every requirement strictly from `CONTRACT.md`, while 11/11 wrong and strong-competent controls fail `0.0`.

---

## 2. Absolute Final Gate: 2025–2026 Full-Text Paper, Official Repo & Day-1 Anonymity

| Gate Item | Verified Result | Status |
|---|---|---|
| `paper.txt` (`>= 14,000` chars) | Exists, **25,766 chars** (25,932 bytes), full 2026 preprint (`arXiv:2609.08627v1`, MIART Workshop at MICCAI 2026) | PASS |
| `paper.pdf` | Exists, valid `%PDF-1.7`, 13,104,220 bytes (11 pages) | PASS |
| `upstream-repo/` | Exists, `git rev-parse HEAD = 8113758ecc2e00982dd3aeadb9673432881d5669` (`tomasguija/synthrct`) | PASS |
| `PROVENANCE.md` | Exists (2,964 bytes); exact 2026 venue + §2.1–§3.4 Eqs/Figs ↔ `src/rctsynth/` file mapping | PASS |
| Provenance leak scan (`tasks/...`) | **0 matches** in all agent-visible files (`instruction.md`, `task.toml`, `environment/*`, `solution/*`). Only verifier-only `tests/NOTICE` (MIT license notice) and task-ID docstring in `tests/verify_bme222.py` exist strictly inside `tests/`. | PASS |
| Anonymity & infra leak scan (`tasks/...`) | **0 matches** across the entire task directory for usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirrors. | PASS |
| Harbor Oracle / Nop Receipts | `oracle = 1.0` (`50/50`, `16.51 s`, `759.2 MiB`), `nop = 0.0` (`7/50`, `13.96 s`), identical `task_checksum`, zero exceptions. | PASS |

---

## 3. Adjudication Decision

Approved and finalized as **`sol62-medium-unsolved-0of1`** (`status: "finalized"`, `score: 96`). Artifacts written to `C-FINAL-DGX.json` and `C-FINAL-REPORT.md`.
