# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2)

- **Task ID**: `bme-123-ieeetmc-radarode-an-ode-embedded-d` (`T08_BSWS`, `neuro-signal`)
- **Verdict**: `ready_for_luna`
- **Audit Score**: **98 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Requirement | Verification Result | Status |
| --- | --- | --- |
| Publication year in `(2025, 2026)` | `seed_spec.json` confirms `pub_year = 2025` (IEEE TMC 2025, arXiv:2408.01672v2) | PASS |
| `paper.txt` exists (`>= 14,000` chars) | `85,892` bytes on disk (`authoring/.../paper.txt`) | PASS |
| `paper.pdf` exists & valid PDF | Valid PDF v1.4, 17 pages (`authoring/.../paper.pdf`) | PASS |
| `PROVENANCE.md` crosswalk | Maps concrete paper sections/equations/figures/tables (II.A–B, III.B–C, IV.A–D, V.A–E) directly to `upstream-repo/` files (`MMECG_to_SST.m`, `Projects/radarODE_plus/nets/ODE_solver.py`, `utils/ODE/equations.py`, `utils/ODE/ode_params.py`, `nets/decoder.py`) and clearly distinguishes synthetic Round 2 extensions | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `7ac6a7f73031aed8ff2b0cb1773563f241e02bc8` (exact match to `seed_spec.json`) | PASS |
| Critical-path upstream code integration | Verified `environment/nets/equations.py`, `ode_params.py`, and `ODE_solver.py` (`default_input`, `ode1_solver`, `scale_output`, `ECGParameterEstimator`) and `decoder.py` (`CNNLSTMDecoder`) directly vendor the upstream PyTorch cardiac ODE solver on the mandatory readout/evaluation path. `tests/ref_nets/` matches `environment/nets/` byte-for-byte, and `ctrl2_standalone_bypass` scores `0.0` (`SourceIntegrity` fail). | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Full-directory regex scan** across all 25 files in `tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d/` for paper title (`radarode`), authors (`Yuanyuan`, `Runwei`, `Lingxiao`, `Rui Yang`, `Yutao`, `Eng Gee`), venue (`IEEE`, `TMC`), arXiv/bioRxiv/DOI (`2408.01672`, `arxiv`, `biorxiv`, `doi.org`), repo URLs (`zyy0844`, `github.com`, `gitlab.com`), local users (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), internal paths (`/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches**.
- **`task.toml` check**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T08_BSWS"`, `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, no `[verifier.environment]` block.
- **Public handoff integrity**: All 12 agent-visible public files match the SHA-256 digests in `PUBLIC-HANDOFF.md` bit-for-bit.
- **Docker hygiene**: No leftover `bmebench-b-*` or task-specific temporary images remain on host.

---

## 3. Real-BME-Systems Authenticity & Environment Gate

- **Domain Authenticity**: Genuine non-contact millimeter-wave cardiac vibration-to-ECG inverse problem built directly on the upstream PyTorch dynamical cardiac ODE model (`d_x_d_t`, `d_y_d_t`, `d_z_d_t`, `ODEParams`, `ode1_solver`), combining 50-point spatial cardiac chest displacement, unreported receiver bank switching, intra-epoch quadratic+linear drift, dual-echo multipath reflections, cross-epoch mechanical filling/load memory (`L, U, ρ`), structured spatial background interference, and PQRST electrical waveform synthesis. Not a stdin/stdout JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-thread CPU math env vars (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and copies only `nets/`, `CONTRACT.md`, `smoke.py`, and `NOTICE`.
  - 100% offline deterministic CPU execution (`network_mode = "no-network"`, `gpus = 0`).
  - Peak RSS measured at `410.64 MiB` — well within the `< 3 GiB` (`3072 MiB`) limit.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Non-triviality & Anti-Recipe**: Non-convex streaming inverse problem requiring simultaneous calibration/switching detection, spatial-spectral whitening, drift estimation, multipath dual-echo separation, and cross-epoch nonlinear mechanical memory inversion. `CONTRACT.md` specifies the forward generative laws, interface, readout, and SLA limits with **zero closed-form inverse-solver recipes**.
- **100% Fairness**: Every requirement (types/shapes/ranges, `>= 450 ms` inter-beat spacing across all 47 intervals, `< 3 GiB` RSS, `<= 1e-12` full and epoch-0 causal replay determinism, 6 session error formulas, 13 regimes, and all 78 SLA upper limits) is explicitly defined in `instruction.md` and `environment/CONTRACT.md`.
- **Oracle Headroom**: Across all 78 continuous SLAs on the shipped blind panel (`MASTER_SEED = 2026123010`), oracle headroom lies cleanly in **`[15.94%, 24.04%]`** (every axis exceeds the `>= 15%` fair headroom bar).
- **Oracle Cleanliness**: Audited `solution/solve.sh`, `solution/decoder.inc`, and `solution/ODE_solver.inc`. `solve.sh` only populates code below `# EDIT BELOW\n` in `nets/decoder.py` and `nets/ODE_solver.py`; zero access to `/tests/`, zero hardcoding, zero cheating.
- **Verified Wrong Controls (`b-controls/r2_results/*.json`)**:
  - `ctrl1_nop`: `reward = 0.0` (`1/82`, `0/160` valid)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`0/1`, rejected by `SourceIntegrity`)
  - `ctrl3_decoupled_static`: `reward = 0.0` (`4/82`, 78/78 SLAs failed)
  - `ctrl4_r1_winning_strategy`: `reward = 0.0` (`4/82`, 78/78 SLAs failed)
  - `ctrl5_strong_competent_baseline`: `reward = 0.0` (`4/82`, 78/78 SLAs failed)
  - `ctrl6_archived_r1_winner` (actual archived Round-1 `gpt-6.2-sol medium` winner): `reward = 0.0` (`4/82`, 78/78 SLAs failed)
  - `ctrl7_strong_gn_baseline` (ultra-strong joint Gauss-Newton baseline): `reward = 0.0` (`65/82`, 17 SLAs failed across 5 regimes `Recovery`, `Reflection`, `Dense`, `Fast`, `Fast dense` and all 6 axes)

---

## 5. Verification of Role B's Native Harbor 0.28.0 Receipts

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-123-ieeetmc-radarode-an-ode__oQ39PDu`)**:
  - `task_checksum`: `3bfd2fefb7a90d8bf3ac6109dbe0d936e4ecd72640aaa766c503daf3464ea526`
  - `exception_info`: `null`
  - `verifier/reward.txt`: `1.0` (`verifier_result.rewards.reward = 1.0`)
  - `verifier/results.json`: `82/82` mandatory checks passed, `160/160` sessions valid/separation-ok/memory-ok, `runtime_sec = 80.311 s` (`12.45×` under `1000 s` timeout), `peak_rss_mib = 410.64 MiB`, min headroom `15.94%`, max headroom `24.04%`.
- **Nop (`bme-123-ieeetmc-radarode-an-ode__sjAH9N7`)**:
  - `task_checksum`: `3bfd2fefb7a90d8bf3ac6109dbe0d936e4ecd72640aaa766c503daf3464ea526` (identical to oracle)
  - `exception_info`: `null`
  - `verifier/reward.txt`: `0.0` (`verifier_result.rewards.reward = 0.0`)
  - `verifier/results.json`: `1/82` passed (`SourceIntegrity` only), `0/160` valid, `runtime_sec = 1.51 s`.
- **Freshness check**: Harbor oracle receipt timestamp (`2026-12-30 11:01:49 +0800`) is strictly newer than the latest modified file in `tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d/` (`2026-12-30 10:59:46 +0800`).

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **128-pt DFT Fractional Delay/Phase Transform & Pilot Placement** (`phantom_gen.py:_transform_bank_h`, `_transform_single_vib`, `generate_session`):
   - Verified 65-tap zero-padding to 128 (`rfft(..., n=128)`), `M[0] = cos(phi)`, `M[1..63] = exp(i(phi - omega_k*tau))`, `M[64] = cos(phi - pi*tau)`, Hermitian `irfft` crop to 65 taps with endpoints 0 and 64 zeroed, per-packet progress `u = clip(c/N, 0, 1)` applied to both primary and reflected packets, pilots at `u = 0` on slices `1248:1313` and `1448:1513` (tap 32 at 1280 and 1480), and end-setting carry at `u = 1`. **Exact 1:1 match.**
2. **Cross-Epoch Mechanical Memory & Nonlinear Coupling** (`phantom_gen.py:generate_session` lines 513–526):
   - Verified `L = exp(-Δ/580) L_post`, `U = exp(-Δ/310) U_post`, `ρ = clip((160 - Δ)/55, -1.5, 1.5)`, `A`, `B`, `c0`, `c1`, `a0`, `a1`, and cubic-damped `L_post`, `U_post` updates across epoch boundaries on the concatenated clock. **Exact 1:1 match.**
3. **Readout, 6 Metric Formulas, 78 SLA Thresholds & Isolation** (`grade.py`, `zygote_worker.py`, `ref_nets/readout.py`):
   - Verified all 6 session error formulas (`R`, `RR`, `T`, `Wave`, `Cycle`, top-8 `Peak` with multiplicity), all 78 SLA threshold constants across 13 regimes, `>= 90.0` sample (`450 ms`) separation across all 47 intervals, `<= 1e-12` full and epoch-0 causal replay in brand-new zero-truth zygotes, and isolated staging of only authorized `nets/` modules. **Exact 1:1 match.**

---

## Final Decision

All mandatory audit gates pass with zero defects. Approved for **`ready_for_luna`**.
