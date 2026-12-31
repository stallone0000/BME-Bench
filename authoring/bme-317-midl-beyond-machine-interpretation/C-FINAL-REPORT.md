# Role C Final Gate Adjudication Report — `bme-317-midl-beyond-machine-interpretation`

**Status:** `finalized`  
**Difficulty Label:** `sol62-medium-unsolved-0of1`  
**Gate Mode / Round:** `sol62_medium_x1` / Round `0`  
**Audit Score:** `96 / 100`  
**Subdomain / Stack:** `T01_BSP` / `neuro-signal` (`gpu_required = false`)

---

## 1. Native Harbor 0.28.0 `gpt-6.2-sol medium` Trial Adjudication

- **Trial Directory:** `synth/harbor-jobs/bme-sol-bme-317-midl-beyond-mach-r0-a1-1798718258/bme-317-midl-beyond-machine-inte__pcuqgq2`
- **Execution Validity:** **VALID** (`exception_info: null`, `reward_valid: true`, `rate_limited: false`, `0` errors in `agent/codex.txt` across `133` JSONL events / `67` completed items / `22` completed shell commands; agent runtime `~503s`, verifier runtime `155.659s <= 600s`, peak RSS `918.66 MiB <= 3072 MiB`).
- **Solver Effort & Behavior:** The solver read `CONTRACT.md` and all fixed pipeline files, implemented both `restore` (`ecg_data.py`) and `encode` (`ecg_loss.py`), preserved frozen prefixes byte-for-byte, built and iterated against its own local synthetic ECG test harness, passed `smoke.py`, and verified determinism, bounds, and limb-lead identities.
- **Verifier Outcome (`reward = 0.0`, `24 / 39` checks passed, `15 / 39` failed):**
  - **Passed `9 / 9` `integrity_and_anti_bypass` checks** (frozen SHA-256/AST integrity, no module shadowing, clean `stream.py` IPC, `0.0` determinism/site-isolation diff, `0.0` restore→encode handoff diff, `918.66 MiB` RSS).
  - **Passed `13 / 13` `physical_invariants_and_boundaries` checks** (all 12 sites + boundary probe: finite bounds, `0.0` mV Einthoven/Goldberger error).
  - **Passed `2 / 5` `pooled_contract_slas` (report transfer):**
    - `pooled_correction_credit = 0.98095 >= 0.810` (PASS)
    - `pooled_confirmation_credit = 0.97501 >= 0.807` (PASS)
  - **Failed `3 / 5` `pooled_contract_slas` and `0 / 12` sites on 12-lead ECG waveform restoration:**

| Metric | Contract Pooled Limit | Oracle (1.0) | `gpt-6.2-sol medium` (0.0) | Adjudication |
|---|---:|---:|---:|---|
| `pooled_qrs_error` | `<= 0.066` | `0.05279` (`+20.0%`) | `0.09641` (FAIL) | Genuine DSP/restoration shortfall |
| `pooled_surrounding_error` | `<= 0.112` | `0.08848` (`+21.0%`) | `0.23231` (FAIL) | Genuine DSP/restoration shortfall |
| `pooled_slope_error` | `<= 0.098` | `0.07831` (`+20.1%`) | `0.11494` (FAIL) | Genuine DSP/restoration shortfall |
| `pooled_correction_credit` | `>= 0.810` | `0.97756` (`+20.7%`) | `0.98095` (PASS) | Strong paired-transfer encoding |
| `pooled_confirmation_credit` | `>= 0.807` | `0.97078` (`+20.3%`) | `0.97501` (PASS) | Strong paired-transfer encoding |

- **Root-Cause Verification (No Task or Grader Bug):**
  - The solver failed strictly due to authentic biomedical signal-processing complexity explicitly specified in `CONTRACT.md`:
    1. **Baseline drift & piecewise TP steps (Sites 0–1, `surrounding_error = 0.419 / 0.402` vs `<= 0.123`):** Its global cubic B-spline with uniform curvature penalty smeared sharp TP step shifts across adjacent P and T waves instead of leveraging high-pass physical-scale recovery plus beat-anchored diastolic PCHIP detrending.
    2. **EMG bursts & powerline harmonics (Sites 6–7, `slope_error = 0.136 / 0.146` vs `<= 0.113`):** It notched only 50/60 Hz fundamentals (missing 2nd harmonics) and applied a 29 Hz Butterworth LPF that attenuated true QRS slopes while leaving burst interference.
    3. **Multi-lead beat variability, sparse limb-gain faults, dropouts, and pops (Sites 2–5, 8–11):** Per-lead smoothing and heuristic beat shrinkage could not simultaneously reject electrode pops/dropouts and preserve beat-to-beat QRS dilation, frontal rotation, and P/T shifts without coupled low-rank multi-lead spatial compression and iteratively reweighted basis fitting.
  - Every tested invariant, artifact class, metric slice, and SLA matches `CONTRACT.md` verbatim, and the verified native Harbor oracle clears all 39/39 checks with `18.2%–23.8%` headroom (`reward = 1.0`, `nop = 0.0`).

---

## 2. Absolute Final Gate — 2025–2026 Paper, Official Repo & Day-1 Anonymity

- **`paper.txt`:** Present (`46,061` bytes / `45,583` chars, `>= 14,000` chars).
- **`paper.pdf`:** Present (`1,504,178` bytes, valid `%PDF-1.7`).
- **`upstream-repo/`:** Present, verified `git rev-parse HEAD = 0ae51b205c974bcbd388e3127c2dcd6cc43e46c2` (`https://github.com/tyoung089/overread_ecg`), with `preprocess_ecg_250hz` and `paired_loss` grounded on the critical path.
- **`PROVENANCE.md`:** Present with exact 2026 venue (`MIDL 2026, PMLR 315, 36–55`) and section/equation/figure ↔ upstream repo file/line mapping.
- **Zero Provenance & Anonymity Leaks in `tasks/bme-317-midl-beyond-machine-interpretation/`:** Full recursive scan confirmed `0` leaks of paper title, authors, venue, DOI, URLs, repo/method names, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs.

---

## 3. Final Decision

Task `bme-317-midl-beyond-machine-interpretation` is **finalized** as **`sol62-medium-unsolved-0of1`** (`score = 96`, `harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `real_systems_verified = true`, `anonymity_clean = true`, `gpu_required = false`).
