# Role B Blind Independent Grader & Verification Report — `bme-230-naturemethod-squidiff-predicting-c`

## 1. Blind Independence & Pre-Check Audit
- **Blind surface verified before designing `tests/`**: `instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/network.py`, `environment/diffusion.py`, `environment/engine.py`, `environment/frozen.npz`, `environment/smoke.py`, and `authoring/bme-230-naturemethod-squidiff-predicting-c/PUBLIC-HANDOFF.md`.
- **SHA-256 manifest**: All 9 files matched `PUBLIC-HANDOFF.md` byte for byte.
- **Day-1 anonymity & provenance check**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in the blind surface, `frozen.npz` zip metadata (all entry timestamps `(1980, 1, 1, 0, 0, 0)`, empty comment), or the newly written `tests/`.
- **Container & base image**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread BLAS/PyTorch env vars, and places read-only reference copies in `/opt/panel/`.
- **Real-BME-Systems authenticity**: Genuine upstream diffusion-trajectory MLP architecture (`MLPModel`, `EncoderMLPModel`, `GaussianDiffusion`, `ddim_reverse_sample`, `ddim_sample`) with trained `frozen.npz` weights coupled to a fully specified, multi-well longitudinal pooled-transcript + pulse-reader inference system (`CONTRACT.md`). No ambiguity or contradiction found in `CONTRACT.md`.
- **Blind independence confirmation**: The complete hidden verifier (`tests/`) was designed, calibrated, and frozen strictly from `CONTRACT.md` without inspecting `solution/` or prior Round-0 `tests/`. When subsequently evaluated against Role A's unseen oracle via native Harbor 0.28.0, all 35 exact conditional score ratios (6 regimes × 5 metrics + 5 pooled) agreed at `1.000000`.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- [`test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/test.sh): Entry point (`chmod +x`) setting 2-thread CPU limits, `trap cleanup EXIT`, and guaranteed `/logs/verifier/{results.json,reward.txt}` emission.
- [`reference.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/reference.py): Independent float32 DDIM reverse/forward atlas calibration (`ref_atlas`), independent float64 Tucker-factorized coupled tensor-HMM (`22^3 × 3 × R`) + exact log-space bitmask permanent marginals (`solve_exact`, cross-checked against brute-force enumeration to `2.2e-16`), and exact conditional expected loss computation (`compute_scores`).
- [`regimes.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/regimes.py): Deterministic generator producing **3 unscored boundary batches** + **6 equal-weight adversarial scored regimes** sampled from the exact forward physical law.
- [`candidate_runner.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/candidate_runner.py): Single-worker isolated subprocess (`/workspace` on `sys.path`, `/tests` removed) instrumenting `model.encoder.forward`, `model.forward`, `clock.ddim_reverse_sample`, and `clock.ddim_sample` on every batch, plus bitwise determinism replay, direct `clock.resolve` input immutability check, peak RSS (`VmHWM`/`ru_maxrss <= 2048 MiB`), and wall time (`<= 400 s`).
- [`verify.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c/tests/verify.py): Orchestrates static SHA-256 + AST integrity checks against `/opt/panel`, reference evaluation, isolated candidate execution, hard invariant validation, and ratio grading (`53` total mandatory checks across `10` families).

### Hidden Families & Regimes (`53` Total Mandatory Checks)
1. **`integrity` (4 checks)**: Byte-for-byte SHA-256 match of `engine.py` and `frozen.npz`; AST match of `network.py` (outside `EncoderMLPModel.trajectory_codes`) and `diffusion.py` (outside `GaussianDiffusion.atlas` and `GaussianDiffusion.resolve`).
2. **`runtime` (5 checks)**: Worker wall budget (`<= 400 s`), peak RSS budget (`<= 2048 MiB`), bitwise identical replay on `handover_bijection_ambiguity`, direct `clock.resolve` input immutability, and hard invariants on direct `resolve` output.
3. **`boundary_edge` (3 unscored batches)**:
   - `edge_minimal_single_well` (`N=1, T=1, K=1, Q=1`, `window=[0]`, zero counts in `y`/`pulse`, `meter=[[1]]`).
   - `edge_full_handover_forced_cycle` (`N=3, T=3, K=1, Q=3`, `window=[1,1,1]`, forced non-identity cyclic bijection, intermediate `meter=0`, final `meter=Q=3`, zero counts).
   - `edge_no_handover_reversals` (`N=2, T=4, K=24, Q=2`, `window=[0,0,0,0]`, phase reversals, all visits metered including zeros).
4. **Six Equal-Weight Adversarial Scored Regimes (6 × 6 = 36 checks + 5 `pooled_sla` checks)**:
   - **`handover_bijection_ambiguity`** (`N=12, T=6, K=6, Q=6`, `window=[1..1]`): 8-well Sinkhorn-killer cycle (`0.60/0.40` routing where Sinkhorn is a fixed point at `0.60` while exact permanent concentrates to `0.963`) + two 2-well near-tied MAP-killer pairs (`0.545/0.455` and `0.521/0.479`).
   - **`supply_crunch_Z_normalization`** (`N=8, T=9, K=6, Q=5`, intermediate + final metering): Strong state-dependent activity probabilities + extreme `accept` contrast near supply cap `Q` exposing any solver omitting the state-dependent denominator `Z(t,r,m,s)`.
   - **`residue_carryover_switching`** (`N=8, T=8, K=5, Q=7`, parity `accept`): High-contrast pulse residue flag `h = s_m mod 2` coupled with rapid valve switching and asymmetric capture `mix`.
   - **`pooled_xor_reversals`** (`N=9, T=9, K=12, Q=8`): Shared opposing gene programs with blended `mix`, XOR `accept` and XOR pulse signal encoding, plus non-monotone phase reversals.
   - **`backward_smoothing_horizon`** (`N=8, T=10, K=6, Q=8`): Low-SNR early visits (`t=0..6`) followed by high-gain late transcripts, sharp pulses, and late metering (`t=7,9`) requiring multi-step backward smoothing.
   - **`full_scale_coupled_plate`** (`N=12, T=10, K=24, Q=10`, degree-4 routing): Max-contract scale combining all coupled mechanisms simultaneously.

## 3. Wrong-Control Discrimination Matrix (All Run Against Frozen `tests/test.sh`)
Control scripts are stored privately in [`b-controls/run_r1_controls.py`](file:///data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c/b-controls/run_r1_controls.py) (outside `tasks/`).

| Control | Description | Reward | Pass / Total | Failed Families | Key Failing Metrics (SLA: pooled `<= 1.24`, regime `<= 1.30`) |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `4/5` | `runtime` | Raises `NotImplementedError` in `trajectory_codes` |
| `ctrl2_standalone_bypass` | Compilable bypass skipping encoder & DDIM samplers, uniform marginals | `0.0` | `7/53` | `runtime`, `boundary_edge`, all 6 regimes, `pooled_sla` | Blocked by upstream execution hooks, atlas error, and meter conservation |
| `ctrl3_decoupled_static_naive` | Exact atlas + forward-only decoupled 3-lineage HMM + naive meter scaling | `0.0` | `19/53` | All 6 scored regimes + `pooled_sla` | Pooled: `Expr=2.631`, `Phase=1.679`, `Act=2.630`, `Cap=2.671`, `State=1.564` |
| `ctrl4_strong_meanfield` | **Strong competent baseline**: exact atlas + 264-state coupled `(r,j,b)` macro-HMM + 5-iter CAVI 3×22 lineage HMM + exact permanent + exact meter conservation | `0.0` | `41/53` | `supply_crunch_Z_normalization`, `pooled_xor_reversals`, `full_scale_coupled_plate`, `pooled_sla` | Pooled: `Act=1.342`, `Cap=1.242`, `State=1.252`; Regimes: `Act` up to `2.785`, `Cap` up to `1.997`, `State` up to `1.749` |
| `ctrl5_strong_exact_hmm_map` | Exact `22^3×3×R` single-well HMM + Hungarian MAP bijection | `0.0` | `52/53` | `handover_bijection_ambiguity` | `Capture=1.502 > 1.30` on `handover_bijection_ambiguity` |
| `ctrl6_strong_exact_hmm_sinkhorn` | Exact `22^3×3×R` single-well HMM + 60-iter Sinkhorn-Knopp scaling | `0.0` | `52/53` | `handover_bijection_ambiguity` | `Capture=1.475 > 1.30` on `handover_bijection_ambiguity` |
| `ctrl7_round0_winner` | Exact archived Round-0 `gpt-6.2-sol` winning solver (`a-controls/r0_winner`) | `0.0` | `8/53` | `runtime`, `boundary_edge`, all 6 regimes, `pooled_sla` | Fails meter conservation (`err = 0.50–9.20 > 1e-5`) across every batch |

Additional single-mechanism ablations verified during calibration (`no_Z`, `no_residue`, `fwd_only`, `row_indep`) all likewise failed (`0.0`) on `>= 2` scored regimes.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle` (`bme-230-naturemethod-squidiff-predicting-c-oracle`)**:
  - `reward.txt`: **`1.0`** (`53/53` checks passed, `0` Harbor exceptions)
  - Total Harbor job runtime: `60s`
  - Verifier elapsed (`total_verify_sec`): **`45.34s`** (`reference_sec = 14.84s`, `worker_wall_sec = 29.60s`)
  - Timeout margin: `verifier.timeout_sec = 600.0s` = **`13.2×`** oracle verify time (`>= 4×` required); worker wall `29.60s` vs `400.0s` limit (`13.5×` margin)
  - Peak RSS: **`1091.7 MiB`** vs `2048.0 MiB` limit (`46.7%` memory headroom)
- **Harbor `nop` (`bme-230-naturemethod-squidiff-predicting-c-nop`)**:
  - `reward.txt`: **`0.0`** (`4/5` checks passed, `0` Harbor exceptions, total job runtime `30s`)

### Oracle vs Strong Baseline vs SLA Headroom Table

| Score Axis | Oracle Pooled Ratio | `ctrl4_strong_meanfield` Pooled | `ctrl3_decoupled_naive` Pooled | Pooled SLA Max | Oracle Headroom | Max Regime SLA | Oracle Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| Expression | `1.000000` | `1.134802` | `2.630922` | `1.24` | `19.35%` | `1.30` | `23.08%` |
| Phase | `1.000000` | `1.103907` | `1.679256` | `1.24` | `19.35%` | `1.30` | `23.08%` |
| Activity | `1.000000` | **`1.342116` (FAIL)** | **`2.629987` (FAIL)** | `1.24` | `19.35%` | `1.30` | `23.08%` |
| Capture | `1.000000` | **`1.241894` (FAIL)** | **`2.671243` (FAIL)** | `1.24` | `19.35%` | `1.30` | `23.08%` |
| State | `1.000000` | **`1.252395` (FAIL)** | **`1.564374` (FAIL)** | `1.24` | `19.35%` | `1.30` | `23.08%` |

## 5. Docker Hygiene & Final Status
- Temporary verification image `bmebench-b-bme-230-naturemethod-squidiff-predicting-c:verify` removed; zero orphaned containers remain.
- **Verdict**: `ready_for_c`.
