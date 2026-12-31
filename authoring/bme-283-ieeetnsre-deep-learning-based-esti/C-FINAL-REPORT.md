# Role C Final Gate Adjudication Report — `bme-283-ieeetnsre-deep-learning-based-esti`

- **Verdict**: `finalized` (`sol62-medium-unsolved-0of1`)
- **Score**: **96 / 100**
- **Subdomain / Stack**: `T08_BSWS` / `neuro-signal` (`gpu_required: false`, CPU-only)
- **Round / Gate Mode**: Round 0 / `sol62_medium_x1` (`openai/gpt-6.2-sol`, `reasoning_effort=medium`)
- **Verified UTC**: `2026-12-31T10:19:02Z`
- **Task Checksum (identical across oracle, nop, and sol62-medium)**: `31dd511fd4fd8c098bb9283e452e27b7c175a6bb0e926dfe27f45c39fea152eb`

---

## 1. Native Harbor 0.28.0 `gpt-6.2-sol medium` Trial Audit

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-283-ieeetnsre-deep-l-r0-a1-1798711573/bme-283-ieeetnsre-deep-learning__bXUxgwj`
- **Execution Validity**: **VALID** (`exception_info: null`, `reward_valid: true`, `rate_limited: false`, zero Harbor/Docker/proxy errors).
  - Agent (`codex 0.179.0`, `openai/gpt-6.2-sol`, `medium`) ran for `557 s` (`902,373` input tokens, `22,975` output tokens, `49` completed items, `18` shell executions) and wrote full implementations into both `frames.py` (19.9 KB) and `gait.py` (16.7 KB), passing `smoke.py` and its own synthetic checks.
  - Verifier ran cleanly in `95.127 s` (`<= 530 s` budget) with `638.06 MiB` peak RSS (`<= 3072 MiB`), invoking the frozen upstream `CNN_BiLSTM` `576` times (`expected >= 576`).
- **Verifier Outcome (`30 / 41` passed, `reward = 0.0`)**:
  - **Passed all structural/physical/runtime checks**: `integrity_and_anti_bypass` (`14/14`), `invariants_and_boundaries` (`7/7`, including antipodal quaternion invariance `dt=0, dP=0`), `determinism_and_statelessness` (`1/1`, `dt=0, dP=0`), and `resource_and_budget` (`2/2`).
  - **Passed 4 / 12 accuracy regimes** (`R03_nonlinear_clock_warp`, `R06_impulsive_artifacts`, `R09_brisk_loading_short_ds`, `R10_slow_prolonged_ds`) and **2 / 5 pooled SLAs** (`pooled_transfer = 1.9215 <= 3.85`, `pooled_loading_rate = 0.3799 <= 0.51`).
  - **Genuine biomedical signal/mechanics failure (11 checks)**:
    - `pooled_total`: `2.4405 > 1.61` (`-51.6%`), failing 8 regimes (`R01`, `R02`, `R04`, `R05`, `R07`, `R08`, `R11`, `R12`; worst `2.9019` on `R07_cadence_drift` and `2.8343` on `R05_mount_vibration`, limit `2.42`). Solver's calibration regression did not adequately exploit multi-segment vertical inertia coupling (pelvic + distal feet) and stride-phase regularization under cadence drift and mount vibration.
    - `pooled_bilateral`: `1.5149 > 1.34` (`-13.1%`), failing `R05` (`1.8000`), `R07` (`1.8424`), and `R12` (`1.8571`) vs `1.72`.
    - `loading_rate` regime limits: failed `R05_mount_vibration` (`0.7839 > 0.59`) and `R12_combined_adversarial` (`0.6322 > 0.59`) due to 9–24 Hz mount vibration leaking into the force derivative.
    - `pooled_clock`: narrowly missed (`0.1662 > 0.16`, `-3.8%`) while passing all 12 per-regime clock limits (`worst = 0.2896 <= 0.32`), confirming the clock SLA is well-calibrated and fair.
- **Fairness & Oracle / Nop Parity**:
  - Verified native Harbor oracle receipt (`bme-283-ieeetnsre-deep-learning__7XnESCh`): `reward = 1.0`, `41/41` passed, `27.203 s`, `596.68 MiB` RSS, `17.12%–24.28%` headroom across all 10 pooled and worst-regime metrics.
  - Verified native Harbor nop receipt (`bme-283-ieeetnsre-deep-learning__UosBMbm`): `reward = 0.0`, `5/7` passed (`modified_frames.py` and `modified_gait.py` failed as expected).
  - `tests/sim_gait.py` and `tests/verify_bme283.py` match `environment/CONTRACT.md` with zero hidden traps or unfair grader bugs.

---

## 2. Full-Text 2025–2026 Paper, Upstream Repo & Day-1 Anonymity Gate

| Gate Item | Status | Evidence |
|---|---|---|
| Full-text 2025–2026 paper | **PASS** | `paper.txt` = `70,506` chars (`>= 14,000`), `paper.pdf` = `2.5 MiB` (IEEE TNSRE 34, 2026, pp. 2729–2740, DOI `10.1109/TNSRE.2026.3697513`). |
| Official `upstream-repo/` | **PASS** | Checkout verified at `f509b8dd289d847be1a7e51220c03209ff4c0c3c`; `environment/encoder.py` matches `upstream-repo/models/cnn_bilstm.py` byte-for-byte. |
| `PROVENANCE.md` mapping | **PASS** | Exact 2026 IEEE TNSRE venue + detailed Paper Sections/Tables/Figures ↔ Upstream Repo Files traceability table. |
| Zero provenance leaks in `tasks/` | **PASS** | Zero paper title, venue, DOI, URL, or author leaks in `instruction.md`, `task.toml`, `environment/`, or `tests/`. (`solution/THIRD_PARTY_NOTICE` holds only the required MIT copyright notice outside the agent-visible container workspace.) |
| Zero anonymity & mirror leaks in `tasks/` | **PASS** | Zero matches for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, or domestic mirror URLs across the entire task directory. |

---

## 3. Final Decision

Task `bme-283-ieeetnsre-deep-learning-based-esti` is **finalized** as `sol62-medium-unsolved-0of1` (score **96 / 100**).
