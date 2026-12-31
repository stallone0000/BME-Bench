# Role B Blind Independent Grader & Verification Report (Round 1)

- **Task ID**: `bme-211-neurips-s-2-m-former-spiking-symme`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Status**: `ready_for_c`

## 1. Blind Pre-Check, Authenticity & Anonymity Audit

1. **Strict Blind Independence**: All verification scripts (`tests/test.sh`, `tests/verify.py`, `tests/workloads.py`, `tests/frozen_circuit.py`) were designed and written strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/*`, `PUBLIC-HANDOFF.md`) without reading `solution/` or Role A private reports.
2. **Real-BME-Systems Authenticity**: Verified authentic wearable auditory EEG inverse/monitoring + nonlinear spiking decoder uncertainty propagation problem. `environment/circuit.py` implements the frozen dual-branch temporal-frequency spiking architecture (`Charge`, `Pulse`, `Gate`, `Local`, `Guide`, `Coactivity`, `DualBlock.observe`), and the receiver must jointly infer 4-bank asynchronous packet timing (`delta`), 8-state Markov electrode contact/bridge dynamics (`S`), unlogged analog front-end per-packet gains (`g`), recording-fixed per-electrode reference pickup coupling (`u`), correlated per-bank motion pickup (`R`), 10-channel AR(2) cortical+ocular+mains sources (`X`), and 8 centered posterior cortical histories propagated through `DualBlock.observe`.
3. **Day-1 Anonymity & Environment Hygiene**:
   - Verified exact SHA-256 matches for all 7 public files listed in `PUBLIC-HANDOFF.md`.
   - Zero provenance leaks (paper title, authors, venue, DOI, arXiv, GitHub URLs) and zero host/path/username/mirror leaks in `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
   - `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` and preserves default root user.
   - `CONTRACT.md` has zero ambiguity, contradiction, or undocumented tie-breaks.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- [`tests/test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme/tests/test.sh): Crash-safe Harbor 0.28.0 main-container entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread BLAS/OMP/Torch caps, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` on every exit path).
- [`tests/frozen_circuit.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme/tests/frozen_circuit.py): Byte-for-byte frozen reference copy of `DualBlock` used both for byte-level integrity checks and for independent `DualBlock.observe` scoring.
- [`tests/workloads.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme/tests/workloads.py): Deterministic fixed-seed hidden workload generator strictly adhering to `CONTRACT.md`:
  - **4 Interface Probes** (`N=128` at `p_loss=0.0`, `N=256` at `p_loss=0.15`, `N=256` at `p_loss=0.08`, plus exact byte-identical repeat on a fresh `DualBlock()`).
  - **60 Scored Recordings** (`N=1536`, 6 adversarial physical regimes × 10 independent recordings):
    1. `slow_reference_motion` (high AR(1) `rho in [0.88, 0.95]`, strong 128-row scale surges `p_surge in [0.60, 0.75]`)
    2. `low_gain` (heavy `0.62x` gain packets `g_probs=(0.55, 0.30, 0.15)` amplifying relative reference pickup)
    3. `asymmetric_bridges` (skewed directional electrolyte bridge states `2..7` in `contact` and `lead`)
    4. `blink_and_mains_surge` (large additive ocular blink bursts + 50/60 Hz line interference surges)
    5. `intermittent_link` (high independent sample missingness `p_loss in [0.12, 0.15]`)
    6. `broadband_pickup` (low `rho in [0.10, 0.22]` broadband unfilterable bank pickup with strong surges)
- [`tests/verify.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme/tests/verify.py): Evaluates **10 test families / 52 mandatory checks**:
  1. `integrity_and_antibypass` (2 checks): Exact SHA-256 of `/workspace/receive.py`, byte-for-byte frozen prefix of `/workspace/circuit.py` up to edit marker, fresh isolated execution via `/workspace/receive.py` on temp `.npz` inputs.
  2. `interface_probes_and_determinism` (6 checks): 90s timeout, `<= 3072 MiB` peak RSS via kernel `wait4`/`ru_maxrss`, shapes/dtypes/finiteness/bounds `[-32, 32]` & `[0, 1]`, mean agreement `<= 1e-8`, `.npy`/`.health.npy` serialization overhead `<= 4096` bytes, repeat determinism `<= 1e-10` with optimal Hungarian path-permutation matching.
  3. `scored_batch_execution_and_contract` (2 checks): 480s timeout, `<= 3072 MiB` peak RSS, full contract validation across all 60 recordings.
  4. `regime_*` (6 families × 6 metrics = 36 checks) + `pooled_sla` (6 checks): All 42 unrounded inclusive upper-bound checks on `(F, M, C, E, S, U)` evaluated through the independent frozen `DualBlock.observe` (CPU float32 taps cast to float64 prior to averaging and scoring).

## 3. Discrimination Matrix (7 Independent Wrong Controls vs Native Harbor Oracle)

All controls were executed in isolated `bmebench-b-bme-211-neurips-s-2-m-former-spiking-symme:verify` containers (`--cpus=2`, 2-thread caps) against the exact final frozen `tests/` suite. All control scripts reside privately under `authoring/.../b-controls/r1/`.

| Candidate | Reward | Cases Passed | Failed Families | Pooled `F` (<=0.0384) | Pooled `M` (<=0.0426) | Pooled `C` (<=0.124) | Pooled `E` (<=0.0275) | Pooled `S` (<=0.0418) | Pooled `U` (<=0.0760) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Harbor `oracle`** | **1.0** | **52/52** | **0/10** | **0.0276** | **0.0335** | **0.0912** | **0.0209** | **0.0337** | **0.0551** |
| Control 1: `01_nop` (Harbor `nop`) | 0.0 | 2/52 | 9/10 | — | — | — | — | — | — |
| Control 2: `02_standalone_bypass` (tampered frozen prefix + stub) | 0.0 | 9/52 | 8/10 | 0.2726 | 0.2309 | 0.7473 | 0.8227 | 0.2656 | 2.5836 |
| Control 3: `03_decoupled_static` (bank-mean + ridge + static contact) | 0.0 | 10/52 | 7/10 | 0.4778 | 0.2566 | 0.6713 | 0.3120 | 0.2538 | 1.1865 |
| Control 4: `04_strong_competent_baseline` (rank-1 SVD + gain energy + offset + HMM + Kalman RTS + diag-cov paths) | 0.0 | 10/52 | 7/10 | 0.5341 | 0.2148 | 0.4472 | 0.2085 | 0.1233 | 0.7717 |
| Control 5: `05_round0_winner_strategy` (archived R0 exact banded AR(2)+HMM+offsets+Cholesky paths, no front-end) | 0.0 | 10/52 | 7/10 | 0.6949 | 0.2575 | 2.3205 | 1.0711 | 0.3292 | 16.0624 |
| Control 6: `06_strong_uniform_u_ablation` (full coupled solver minus per-electrode `u[c]`) | 0.0 | 10/52 | 7/10 | 0.5377 | 0.2108 | 0.4916 | 0.1857 | 0.1387 | 0.9788 |
| Control 7: `07_strong_point_propagate_ablation` (full coupled `restore` + zero-variance replicated `propagate`) | 0.0 | 45/52 | 7/10 | 0.0276 | 0.0335 | 0.0912 | 0.0228 | **0.0481** | 0.0713 |

Key discrimination takeaways:
- The **strong competent baseline** (Control 4) fails all 7 SLA families across all 6 metrics.
- The **archived Round 0 winning strategy** (Control 5) fails catastrophically (`C=2.32`, `F=0.695`) because Round 1's unlogged analog front-end (`g, u, R`) cannot be ignored.
- Even **ultra-strong single-mechanism ablations** fail cleanly: dropping per-electrode `u[c]` estimation (Control 6) fails all 7 SLA families, and dropping posterior uncertainty propagation in `propagate()` (Control 7) fails `S` in all 6 regimes and pooled (`0.0481 > 0.0418`, `-15.0%` margin; worst regime `intermittent_link_S = 0.0500 > 0.0420`, `-18.9%`).

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `52/52` checks passed.
  - Verifier runtime: `83.8 s` total (`4.85 s` probes + `56.48 s` scored batch + `22.47 s` independent frozen `DualBlock.observe` eval).
  - Timeout ratio: `verifier.timeout_sec = 600.0 s` = **`7.16×`** oracle verify time (`>= 4×` satisfied).
  - Peak RSS: `700.0 MiB` (`<= 3072 MiB` budget).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `2/52` checks passed (`40 s` total Harbor job time).

| Regime / Slice | `F` (Headroom) | `M` (Headroom) | `C` (Headroom) | `E` (Headroom) | `S` (Headroom) | `U` (Headroom) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pooled** | `0.0276` (`+28.2%`) | `0.0335` (`+21.3%`) | `0.0912` (`+26.5%`) | `0.0209` (`+24.1%`) | `0.0337` (`+19.5%`) | `0.0551` (`+27.5%`) |
| Slow reference motion | `0.0290` (`+29.0%`) | `0.0349` (`+22.4%`) | `0.0920` (`+27.0%`) | `0.0210` (`+26.1%`) | `0.0341` (`+20.6%`) | `0.0554` (`+28.8%`) |
| Low gain | `0.0268` (`+32.1%`) | `0.0332` (`+25.5%`) | `0.0906` (`+28.1%`) | `0.0205` (`+27.7%`) | `0.0331` (`+22.8%`) | `0.0539` (`+30.8%`) |
| Asymmetric bridges | `0.0284` (`+29.8%`) | `0.0332` (`+24.2%`) | `0.0890` (`+29.4%`) | `0.0202` (`+29.0%`) | `0.0333` (`+22.3%`) | `0.0523` (`+32.7%`) |
| Blink and mains surge | `0.0253` (`+32.6%`) | `0.0299` (`+27.0%`) | `0.0916` (`+26.1%`) | `0.0208` (`+24.3%`) | `0.0332` (`+20.9%`) | `0.0556` (`+27.3%`) |
| Intermittent link | `0.0271` (`+27.9%`) | `0.0343` (`+18.3%`) | `0.0953` (`+23.8%`) | `0.0220` (`+22.7%`) | `0.0350` (`+16.8%`) | `0.0590` (`+22.9%`) |
| Broadband pickup | `0.0287` (`+26.3%`) | `0.0356` (`+18.4%`) | `0.0885` (`+29.8%`) | `0.0207` (`+27.1%`) | `0.0332` (`+22.5%`) | `0.0543` (`+30.2%`) |

- **Minimum headroom across all 42 continuous SLA comparisons**: `+16.77%` (`intermittent_link.S`), with binding pooled axes `S` (`+19.5%`), `M` (`+21.3%`), and `E` (`+24.1%`) squarely in the fair `15%–24%` headroom band.

## 5. Cleanup Verification

- Removed temporary `bmebench-b-bme-211-neurips-s-2-m-former-spiking-symme:verify` Docker image and verified zero lingering containers.
- Verified zero `__pycache__` or stray control files inside `tasks/bme-211-neurips-s-2-m-former-spiking-symme/`.
