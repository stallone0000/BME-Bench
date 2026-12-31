# Role C Final Gate Adjudication Report — `bme-303-ieeejbhi-smartphone-based-detectio`

- **Task**: `bme-303-ieeejbhi-smartphone-based-detectio` (`T08_BSWS`, stack: `neuro-signal`, CPU-only)
- **Final Status**: **`finalized`** (`sol62-medium-unsolved-0of1`)
- **Score**: **`96 / 100`** | **Round**: `0` | **Verified UTC**: `2026-12-31T12:12:39Z`

---

## 1. Harbor 0.28.0 Difficulty Gate (`gpt-6.2-sol`, `medium`, `x1`) Adjudication

- **Trial**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-303-ieeejbhi-smartph-r0-a1-1798717371/bme-303-ieeejbhi-smartphone-base__FwNgmyM`
- **Execution Validity**: **PASS**
  - `exception_info: null`, `reward_valid: true`, `rate_limited: false`, `reward: 0.0`.
  - Agent executed cleanly inside the container for `1,193 s` (`11:42:59Z`–`12:02:52Z`; `161` completed items, `52` completed shell commands / `104` command events, `20,009` reasoning output tokens), implementing custom LTV room-path estimation (`util/contact.py`) and event-free background moment estimation (`models/background.py`), editing `util/dataset.py` and `models/ast_ftms.py`, and testing against its own 16-clip synthetic benchmark before concluding.
  - Verifier executed cleanly (`510.80 s <= 600 s`, peak RSS `654.04 MiB <= 3072 MiB`), passing all 4 integrity/contract checks, reversed-order determinism (`max_dw = 0.0`, `max_dm = 0.0`), and memory limits.
- **Root Cause of `0.0` Reward (`66 / 86` checks passed)**: Genuine biomedical signal-processing difficulty (no task or verifier defect):
  - **Core quantitative SLA failures (191 evaluated clips)**:
    - Pooled `wheeze_preservation`: `0.03004` vs ceiling `0.0262` (`-14.6%` headroom)
    - Pooled `crackle_preservation`: `0.03779` vs ceiling `0.0286` (`-32.1%` headroom)
    - Pooled `interference_rejection`: `0.07564` vs ceiling `0.0618` (`-22.4%` headroom)
    - Per-regime ceiling breaches across 4 hard regimes:
      - `R04_dense_long_multipath`: wheeze `0.05224 > 0.0520` (`-0.5%`), crackle `0.08904 > 0.0580` (`-53.5%`)
      - `R07_sustained_harmonic_wheezes`: interference `0.11049 > 0.0975` (`-13.3%`)
      - `R11_combined_leakage_fast_mod`: crackle `0.08418 > 0.0580` (`-45.1%`), interference `0.14612 > 0.0975` (`-49.9%`)
      - `R12_full_clinical_stress`: interference `0.11000 > 0.0975` (`-12.8%`)
  - **Secondary solver edge-case bug**: On 1 clip (`R01_nominal_balanced[8]`), the solver's own sparse-matrix assembly in `util/contact.py` raised `ValueError: need at least one array to concatenate` (empty `values` list), failing `all_192_clips_valid` and `R01`. Even had that clip succeeded, the solver clearly failed the pooled and per-regime waveform ceilings above (matching its own final note reporting `wheeze_preservation = 0.0347 > 0.0262` on its internal test).
  - **Fairness confirmed**: The solver passed 7 full regimes (`R02`, `R03`, `R05`, `R06`, `R08`, `R09`, `R10`) and met the pooled numeric bounds on `quiet_fidelity` (`0.00858 <= 0.0111`), `spectral_offset` (`0.04762 <= 0.0599`), and `modulation_error` (`0.02952 <= 0.0410`), while the native Harbor oracle passes `86/86` (`reward = 1.0`, `91.06 s`, `613.3 MiB`) and `nop` fails `5/86` (`reward = 0.0`, `63.31 s`, `584.1 MiB`).

---

## 2. Final Provenance, Grounding & Anonymity Gate

| Check | Result | Verified Evidence |
|---|---|---|
| Full-text 2025–2026 paper (`paper.txt`) | **PASS** | `77,101` bytes (`>= 14,000`), IEEE JBHI 2026 (`DOI 10.1109/JBHI.2026.3718492`) |
| Paper PDF (`paper.pdf`) | **PASS** | `5.7 MiB` valid PDF present in authoring dir |
| Official upstream repository (`upstream-repo/`) | **PASS** | Verified checkout `HEAD = 76e1f925452da080f1c90e966b17e1617ca0d69c` (`deep_learning/`) |
| Provenance crosswalk (`PROVENANCE.md`) | **PASS** | Documents exact 2026 venue, DOI, repo commit, and Paper Sections III–V / Eqs. 1–6 / Tables I–XI ↔ upstream files mapping |
| Zero provenance & anonymity leaks in `tasks/bme-303-ieeejbhi-smartphone-based-detectio/` | **PASS** | Recursive regex audit across all task files returned `0` hits for title, authors, venue, DOI, URLs, `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, and domestic mirror URLs |
| Hardware / runtime spec | **PASS** | `task.toml`: `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `author_name = "BME-Bench"`; `FROM bmebench-base-neuro-signal:arm64` |

---

## 3. Adjudication Decision

Task `bme-303-ieeejbhi-smartphone-based-detectio` passes all Role C final gates and is **finalized** as **`sol62-medium-unsolved-0of1`** with `score = 96`.
