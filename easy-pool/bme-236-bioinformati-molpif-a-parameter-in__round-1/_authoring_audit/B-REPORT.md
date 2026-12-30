# Role B Blind Independent Verification Report — `bme-236-bioinformati-molpif-a-parameter-in` (Round 1)

## 1. Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, calibrated, and froze the entire hidden verifier (`tests/exact_dp.cpp`, `tests/suite_gen.py`, `tests/worker.py`, `tests/grade.py`, `tests/test.sh`) strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`, without ever inspecting `solution/`.
- **Public SHA-256 & Day-1 Anonymity**: All 10 public files match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim. Automated scan confirmed zero paper/author/venue/DOI/arXiv/GitHub/local-user/host/path/mirror leaks in `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user (Harbor Codex compatible), sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and matches `task.toml` (`cpus=2`, `memory_mb=4096`, `gpus=0`, `verifier.timeout_sec=600.0`).
- **Real-BME-Systems Authenticity**: Confirmed genuine integration with the upstream molecular parameter interpolation flow (`BFNBase`, `dirichlet_kl_batch`, `GaussianSmearing`, `MAP_ATOM_TYPE_AROMATIC_TO_INDEX`, `ScoreModel.reconstruct` dispatching through `GaussianSmearing` to `interdependency_modeling` and `sample`). Couples 4-epoch ligand torsional trajectories, `r^(-6)` time-averaged truncated-Gaussian distance restraints, competing-risks receptor first-contact hazards, Dirichlet atom-type flow, covalent graph preservation, and 8-particle ensemble compression.
- **Contract Consistency**: Verified `CONTRACT.md` for mathematical well-posedness, tie-break neutrality, and zero hidden traps.

## 2. Independent Hidden Verifier Design (`tasks/bme-236-bioinformati-molpif-a-parameter-in/tests/`)
- **`tests/exact_dp.cpp`**: Self-contained C++17 exact forward-backward bitmask DP (`N <= 14`) with exact posterior Markov-chain backward propagation over a greedy vertex cover of the covalent graph to compute exact `mass[h, i, a]` and `bonds[i, j]` to `~1e-15` precision with zero overflow/underflow. Cross-checked against brute-force `N!` enumeration across `N=2..7, H=1..5` (`max abs diff < 1e-14`). Compiled fresh into a `mktemp -d` directory cleaned via `trap cleanup EXIT`.
- **`tests/suite_gen.py`**: Deterministic (`PCG64`, fixed seed `2026123001`), offline molecular trajectory generator constructing realistic drug-like scaffolds (heteroaromatic 5/6-membered rings, branched polar pharmacophores, disconnected free-atom sites, coherent 1D endpoint torsional pathways with diverging early-epoch trajectories, and competing receptor pocket centers at `2.8–4.4 Å`):
  - **20 Adversarial Boundary & Stability Cases (`F2`)**: covers minimum dims (`N=2, L=3, H=1, P=1`), maximum dims (`N=14, L=80, H=5, P=24`), `N=13`, zero free-free bonds disconnected sites, duplicate identical-coordinate trajectories with distinct priors, extreme small positive `simplex` fractions (`1e-220`), distant pocket (`lambda=0`), `t=0.04/scale=1.5`, `t=0.32/scale=4.0`, tight near-boundary restraint (`|z|=2.42`), negative-signed restraint, extreme dwell (`0.97` early/late), `~80 Å` frame offset, chiral enantiomer pair, skewed prior (`0.997`), and all 13 atom types.
  - **Four Kinetic Timing Regimes (`4 x 768 = 3,072` cases, shuffled together across `F3`–`F6`)**:
    - `F3_regime0_early_burst`: front-loaded dwell `Dir([20, 7, 3, 2])`
    - `F4_regime1_balanced_drift`: balanced dwell `Dir([10, 10, 10, 10])`
    - `F5_regime2_late_gated`: back-loaded dwell `Dir([2, 3, 7, 20])`
    - `F6_regime3_bimodal_switching`: bimodal `0.5*Dir([16,2,2,16]) + 0.5*Dir([2,16,16,2])`
- **`tests/worker.py`**: Runs candidate code inside a fresh isolated `python3 -I` process with `/workspace` at `sys.path[0]`, verifies subclass dispatch and `contacts` propagation (`< 1e-11`), measures exact `.npy` serialization size (`allow_pickle=False`, `<= 1 MiB`), wall time, and peak RSS.
- **`tests/grade.py` & `tests/test.sh`**: Orchestrates **8 hidden families** (`59` graded assertions covering `3,092` unique cases + `24` reverse-order replay cases + `4` integrity/dispatch checks), catches candidate crashes/timeouts safely, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.

## 3. Discrimination Control Matrix (`authoring/.../b-controls/r1_controls/`)
All 7 independent wrong controls (including upgraded Round-0 winning strategy without `F` and three distinct strong competent baselines) were executed end-to-end through `/tests/test.sh` inside Docker (`--cpus=2 --memory=4g`):

| Control | Description | Reward | Pass / Total | Failed Families | Pooled `X` (`<=0.01005`) | Pooled `Y` (`<=0.05380`) | Pooled `B` (`<=0.03435`) | Pooled `R` (`<=0.01432`) | Pooled `F` (`<=0.01940`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `4 / 11` | 7 (`F2`–`F8`) | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Overrides `reconstruct` skipping `GaussianSmearing` / dispatch | `0.0` | `8 / 59` | 7 (`F1`–`F7`) | `inf` | `inf` | `inf` | `inf` | `inf` |
| `ctrl3_decoupled_naive` | Unary-only Sinkhorn ignoring `restraint` & `readout` | `0.0` | `10 / 59` | 6 (`F2`–`F7`) | `inf` | `inf` | `inf` | `inf` | `inf` |
| `ctrl4_round0_winner_no_F` | Upgraded Round-0 strategy: exact Round-1 C++ DP + 1-opt/2-opt on `(X,Y,B,R)` ignoring `F` | `0.0` | `54 / 59` | 5 (`F3`–`F7`) | `0.00669` | `0.02675` | `0.01216` | `0.00793` | **`0.13124`** (`-576%`) |
| `ctrl5_strong_prob_round` | Bug-free exact Round-1 C++ DP + top-K posterior probability rounding | `0.0` | `34 / 59` | 5 (`F3`–`F7`, all 25 SLAs) | **`0.03881`** | **`0.07211`** | **`0.03993`** | **`0.03760`** | **`0.03174`** |
| `ctrl6_strong_greedy_herding` | Bug-free exact Round-1 C++ DP + 1-pass unweighted greedy herding over all 5 metrics | `0.0` | `53 / 59` | 5 (`F3`–`F7`) | **`0.01188`** | `0.02491` | `0.01195` | **`0.01434`** | `0.01801` |
| `ctrl7_strong_no_B_l2Y` | Bug-free exact Round-1 C++ DP + 1-opt on `(X,R,F)` + L2 on `Y`, ignoring `B` & Dir-KL | `0.0` | `54 / 59` | 5 (`F3`–`F7`) | `0.00888` | `0.02874` | `0.02290` | `0.01200` | **`0.02078`** |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **`harbor run ... -a oracle`**: `reward = 1.0`, `59 / 59` pass, `0` exceptions.
  - Verifier total wall time: **`31.74 s`** (`verifier.timeout_sec = 600.0 s` = **`18.9x`** oracle verify time, well above `>= 4x`).
  - Main worker: **`19.17 s`** (`<= 500 s`), peak RSS **`1149.6 MiB`** (`<= 3072 MiB`), max `.npy` bytes **`10,400`** (`<= 1,048,576`).
  - Replay worker (24 reverse-order cases): **`0.88 s`** (`<= 60 s`), peak RSS **`530.0 MiB`**, max `mass` / `bonds` diff **`0.00e+00`** (`<= 1e-12`), 24/24 particle multisets identical.
  - Exact posterior precision: `boundary_max_mass_err = 1.67e-14`, `boundary_max_bond_err = 1.68e-14`, `main_max_mass_err = 2.13e-14`, `main_max_bond_err = 2.13e-14` (`<= 2e-6`).
- **`harbor run ... -a nop`**: `reward = 0.0`, `4 / 11` pass (`7` failed), `0` exceptions.

### Oracle Continuous SLA & Headroom Table (All 25 Ceilings)

| Scope | `X` (Ceiling / Headroom) | `Y` (Ceiling / Headroom) | `B` (Ceiling / Headroom) | `R` (Ceiling / Headroom) | `F` (Ceiling / Headroom) |
|---|---|---|---|---|---|
| **Pooled (`F7`)** | `0.008175` (`0.01005` / **`+18.66%`**) | `0.024920` (`0.05380` / `+53.68%`) | `0.011282` (`0.03435` / `+67.16%`) | `0.009344` (`0.01432` / `+34.75%`) | `0.014834` (`0.01940` / **`+23.53%`**) |
| Regime 0 (`F3`) | `0.007999` (`0.01024` / `+21.89%`) | `0.024927` (`0.05550` / `+55.09%`) | `0.011463` (`0.03495` / `+67.20%`) | `0.009369` (`0.01458` / `+35.74%`) | `0.015022` (`0.01977` / `+24.02%`) |
| Regime 1 (`F4`) | `0.008141` (`0.01024` / `+20.50%`) | `0.023835` (`0.05550` / `+57.05%`) | `0.010850` (`0.03495` / `+68.96%`) | `0.009236` (`0.01458` / `+36.65%`) | `0.014026` (`0.01977` / `+29.05%`) |
| Regime 2 (`F5`) | `0.008315` (`0.01024` / `+18.79%`) | `0.024183` (`0.05550` / `+56.43%`) | `0.011452` (`0.03495` / `+67.23%`) | `0.009355` (`0.01458` / `+35.84%`) | `0.015243` (`0.01977` / `+22.90%`) |
| Regime 3 (`F6`) | `0.008243` (`0.01024` / `+19.50%`) | `0.026736` (`0.05550` / `+51.83%`) | `0.011362` (`0.03495` / `+67.49%`) | `0.009416` (`0.01458` / `+35.42%`) | `0.015047` (`0.01977` / `+23.89%`) |

- **Minimum headroom across all 25 continuous SLAs**: **`+18.66%`** (`>= 15%` everywhere; binding `X` and `F` axes sit squarely in the `18%–24%` sweet spot).
- **Docker Cleanup**: Removed `bmebench-b-bme-236-bioinformati-molpif-a-parameter-in:verify` and confirmed zero lingering containers.

## 5. Verdict
`ready_for_c`.
