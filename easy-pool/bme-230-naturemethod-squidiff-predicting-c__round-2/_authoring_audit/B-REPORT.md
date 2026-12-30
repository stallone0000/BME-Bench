# Role B Blind Independent Verifier Report — `bme-230-naturemethod-squidiff-predicting-c` (Round 2)

## 1. Blind Pre-Check & Real-BME-Systems Audit

- **Strict Blindness**: Designed, brute-force verified, and froze the entire hidden verifier under `tasks/bme-230-naturemethod-squidiff-predicting-c/tests/` strictly from the agent-visible contract surface (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Public Handoff & Anonymity Audit**:
  - All 9 SHA-256 digests match `PUBLIC-HANDOFF.md`.
  - Zero provenance, paper title, author, venue, DOI, arXiv, GitHub URL, hostname, username, internal path, or mirror leaks found in `instruction.md`, `task.toml`, `environment/**`, `frozen.npz` archive metadata, or `tests/**`.
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, and caches unmodified originals of `network.py`, `diffusion.py`, `engine.py`, `frozen.npz` under `/opt/panel/`.
- **Real-BME-Systems Authenticity**:
  - Executes through the real upstream diffusion architecture (`EncoderMLPModel`, `MLPModel`, `GaussianDiffusion.ddim_reverse_sample`, `GaussianDiffusion.ddim_sample`) and frozen trained weights (`frozen.npz`, 50 tensors) coupled to a full non-factorized multi-chamber recirculating perfusion HMM with split-cartridge unknown bijections $(\pi, \rho)$, optical continuity assay `seal`, per-well cumulative `meter` readings, and exact plate-wide `balance`.
- **Contract Consistency**: `CONTRACT.md` is unambiguous and mathematically self-contained; all 5 proper conditional scores (`Expression`, `Phase`, `Activity`, `Capture`, `State`) and hard invariants are uniquely specified.

## 2. Independent Exact Reference & Verifier Architecture

Implemented cleanly under `tasks/bme-230-naturemethod-squidiff-predicting-c/tests/` (no `tests/Dockerfile`; Harbor 0.28.0 main-container execution):

- `reference.py`: Independent exact float32 DDIM round-trip atlas calibration (`j=0..11` reverse, `j=12..0` forward at original timesteps `40j`) and exact float64 coupled plate smoother (chain-contracted 3-chamber transitions along `order[t]`, parity-batched BLAS valve/residue kernel, pruned sparse-frontier forward-backward DP over `(mask_pi, mask_rho, sum_D)` with per-edge log-scaling, and lean per-well slice reconstruction). Independently verified against a literal brute-force path + bijection enumerator to `< 4e-15` max absolute error across 5 edge configurations (`cut=0`, `cut=T-1`, `window` all-0/mixed/all-1, `T=1`, reversing flow).
- `regimes.py`: Deterministic workload suite matching `CONTRACT.md` exactly:
  - **3 unscored boundary batches**:
    1. `boundary_minimal_1x1` (`N=1, T=1, K=1, Q=1, C=0, window=[0], meter=[[0]], balance=[0]`, zero counts)
    2. `boundary_registered_end_cut` (`N=4, T=3, K=2, Q=4, C=2=T-1, window=[0,0,0]`, sparse zeros in `prior`/`step` with `Z_t > 0`)
    3. `boundary_cut_zero_full_panel` (`N=4, T=4, K=24, Q=10, C=0, window=[1,0,1,0]`, full 24-gene panel, max `Q=10`, intermediate meters, reversing flow, degree-4 `routing`/`reset`)
  - **6 equal-weight adversarial hidden scored regimes**:
    1. `R1_cartridge_modular_balance` (`N=6, T=6, K=3, Q=6, C=2`): coupled cyclic $(\pi, \rho)$ shift lock, bimodal burst spend, modular `balance` trap, split-cartridge swap.
    2. `R2_overlapping_blocks_cofactor` (`N=8, T=7, K=4, Q=7, C=3`): overlapping cyclic coupling, interleaved registered/unregistered `window`, frustrated ring continuity and balance.
    3. `R3_reversing_flow_uptake` (`N=6, T=8, K=4, Q=8, C=3`): severe flow reversals/permutations in `order[t]`, strong non-factorized upstream-to-downstream `flow`, phase reversals, capacity-gated `accept`.
    4. `R4_valve_residue_demixing` (`N=8, T=6, K=4, Q=6, C=2`): extreme residue-flag (`h = s_m mod 2`) color inversion in `signal`, highly asymmetric mode-selective `mix`, rapid mode switching.
    5. `R5_end_cut_blind_continuity` (`N=8, T=6, K=3, Q=6, C=5=T-1`): zero post-cut pulse visits; shifted overlapping 4x4 blocks where `reset` + `seal[pi(n), rho(n), D_n]` disambiguates $\pi$.
    6. `R6_full_12well_10visit_stress` (`N=12, T=10, K=12, Q=10, C=4`): maximum contract scale (`N=12, T=10, Q=10`), three shifted 4x4 blocks forming one 12-well connected component, full triple coupling + RSS/wall stress.
  - **1 identical-input replay** (`R3_reversing_flow_uptake`): verifies bitwise equality of `profiles`, `cell`, and `capture`.
  - **1 direct `resolve` immutability plate** (`N=3, T=3, K=4, Q=4, C=1`): verifies bitwise immutability of `profiles` and every array in `batch`, plus probability/meter/balance hard invariants.
- `candidate_runner.py`: Isolated worker subprocess monitoring wall clock (`<= 400 s`) and peak RSS (`<= 2048 MiB`), with class-level non-invasive instrumentation on `EncoderMLPModel.forward`, `MLPModel.forward`, `GaussianDiffusion.ddim_reverse_sample`, and `GaussianDiffusion.ddim_sample` verifying genuine execution over all `3N` start/finish anchors, `3N` reverse rows per `j=0..11`, `33N` forward rows per `j=0..12`, and `40j` int64 timesteps with `z_mod`.
- `verify.py` & `test.sh`: Byte-for-byte check of `engine.py`/`frozen.npz`, AST comparison of `network.py`/`diffusion.py` outside the 3 allowed method bodies, `trap cleanup EXIT`, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`63` total checks across `14` families).

## 3. Wrong-Control Discrimination Matrix (7 Independent Controls)

All 7 controls ran inside fresh isolated Docker containers (`--rm --cpus=2`, threads pinned to 2) directly through `/tests/test.sh` (scripts stored privately in `authoring/.../b-controls/run_r2_controls.py`).

| Control | Strategy | Reward | Checks (Pass/Total) | Regimes Failed (>1.24) | Pooled Axes Failed (>1.20) | Pooled Ratios (Expr / Phas / Acti / Capt / Stat) |
|---|---|---:|---:|---:|---:|---|
| `1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `5/6` | N/A (crash) | N/A (crash) | N/A |
| `2_standalone_bypass` | Bypasses encoder/DDIM sampler (constant atlas) + Sinkhorn resolve | `0.0` | `9/63` | `6/6` | `5/5` | `2.151 / 1.662 / 1.426 / 1.888 / 1.362` (also fails all 9 `anti_bypass` hooks & atlas) |
| `3_decoupled_static` | Exact atlas + decoupled per-lineage smoother ignoring flow/residue/plate | `0.0` | `18/63` | `6/6` | `5/5` | `2.200 / 1.879 / 3.255 / 1.690 / 2.186` (also fails meters/balance) |
| `4_strong_sinkhorn_lagrange` | Exact atlas + exact single-well HMM + Sinkhorn bijections + exact Lagrange balance bisection | `0.0` | `62/63` | `1/6` (`R3 Acti=1.247`) | `0/5` | `1.035 / 1.029 / 1.144 / 1.085 / 1.040` (passes all hard/RSS checks; fails R3 SLA) |
| `5_strong_map_bijection` | Exact atlas + exact single-well HMM + alternating Hungarian MAP $(\hat{\pi}, \hat{\rho})$ + exact balance DP | `0.0` | `37/63` | `6/6` | `4/5` | `1.280 / 1.199 / 1.753 / 1.732 / 1.282` (passes all hard/RSS checks; fails 6/6 regimes & 4/5 pooled) |
| `6_archived_r1_winner` | Archived Round-1 winning `gpt-6.2-sol medium` submission (`a-controls/r1_winner`) | `0.0` | `26/63` | `6/6` | `5/5` | `1.329 / 1.241 / 2.098 / 1.595 / 1.311` (also fails hard balance invariants) |
| `7_r1_single_cartridge_bal` | Exact atlas + exact single-well HMM + R1 single-cartridge ($\rho = \pi$) + exact balance | `0.0` | `45/63` | `6/6` | `3/5` | `1.214 / 1.151 / 1.530 / 1.502 / 1.158` (passes all hard/RSS checks; fails 6/6 regimes & 3/5 pooled) |

**Result**: `7/7` independent wrong controls fail `0.0`, including strong bug-free competent baselines passing 100% of hard invariants (`5_strong_map_bijection`, `7_r1_single_cartridge_bal`, `4_strong_sinkhorn_lagrange`) and the archived Round-1 winning strategy (`6_archived_r1_winner`, failing 6/6 regimes and 5/5 pooled axes).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Reward | Exceptions | Checks | Worker Wall | Reference Wall | Total Verify Wall | Peak RSS | Timeout Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | **`1.0`** | `0` | `63/63` | `33.79 s` (limit `400 s`) | `33.58 s` | `67.56 s` | `837.5 MiB` (limit `2048 MiB`) | `8.88x` (`600 s / 67.56 s >= 4x`) |
| `nop` | **`0.0`** | `0` | `5/6` | N/A | N/A | `1.01 s` | N/A | N/A |

### Oracle Continuous SLA Headroom Table

| Score Axis | Oracle Pooled Ratio | Pooled Ceiling | Pooled Headroom | Oracle Max Regime Ratio | Per-Regime Ceiling | Per-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `Expression` | `1.000000` | `1.20` | `20.0%` (`16.7%` rel.) | `1.000000` | `1.24` | `24.0%` (`19.4%` rel.) |
| `Phase` | `1.000000` | `1.20` | `20.0%` (`16.7%` rel.) | `1.000000` | `1.24` | `24.0%` (`19.4%` rel.) |
| `Activity` | `1.000000` | `1.20` | `20.0%` (`16.7%` rel.) | `1.000000` | `1.24` | `24.0%` (`19.4%` rel.) |
| `Capture` | `1.000000` | `1.20` | `20.0%` (`16.7%` rel.) | `1.000000` | `1.24` | `24.0%` (`19.4%` rel.) |
| `State` | `1.000000` | `1.20` | `20.0%` (`16.7%` rel.) | `1.000000` | `1.24` | `24.0%` (`19.4%` rel.) |

## 5. Hygiene & Verdict

- Temporary verification image `bmebench-b-bme-230-naturemethod-squidiff-predicting-c:verify` removed; zero orphaned containers.
- Independent blind oracle verification passed `63/63` (`1.000000` across every score and regime).
- Status: **`ready_for_c`**.
