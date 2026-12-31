# Role B Blind Independent Verifier Report — `bme-245-pnas-stim1-transmembrane-helix-dim`

## 1. Pre-Check & Authenticity Audit (Blind)

Before reading `solution/` or any non-public authoring files, all 11 agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `PUBLIC-HANDOFF.md` were audited:

- **SHA-256 Handoff Integrity**: All 11 digests match `PUBLIC-HANDOFF.md` verbatim.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, authors, venues, DOIs, arXiv IDs, GitHub/mirror URLs, local paths, usernames, or hostnames appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Container & Harbor Hygiene**: `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64` with default root user and CPU thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`). `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Confirmed genuine transmembrane helix dimerization transition-path-sampling & reaction-coordinate estimation task built on upstream `RCModel` / `RCModelSelector` / `TrainSet` abstractions (`core/rcmodel.py`, `core/selector.py`, `core/trainset.py`), coupling short-run restrained + capture-degraded CTMC jump counts with long-run archive-biased first-passage shooting pairs and constrained Pareto shooting-point allocation under per-site restart budgets.
- **Contract Consistency**: All physical equations, bounds, observation schemas, integration rules, budget formulas, and 13×5 SLA limits in `CONTRACT.md` are unambiguous and mutually consistent.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed, implemented, and frozen 100% blind to `solution/` strictly from `CONTRACT.md`:

- **`tests/test.sh`**: Entrypoint enforcing CPU thread caps (`=2`), isolated temporary workspace with `trap cleanup EXIT`, crash/timeout resilience, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output.
- **`tests/workload.py`**: Deterministic hidden workload generator (`seed=2026123105` for the 864-window benchmark, `seed=2026123199` for interface probes) synthesizing:
  - Authentic 37-residue two-helix 3D collective variables `(N, M, 77)` (matched backbone/side-chain switching contacts with glycine missing side chains using backbone sites, center distance, and unsigned tilt angles).
  - Smooth + localized membrane-helix free-energy landscapes `F` and cylindrical-metric symmetric mobilities `(Dr, Dc)` solved in float64 via exact sparse linear systems for `(p_true, pi_true, rho_true, cap, C*)`.
  - **6 Acquisition Regimes** (144 windows each; 3 with $f>0$, 3 with $f<0$): `acq_pos_linear`, `acq_pos_angular`, `acq_pos_heavy_loss`, `acq_neg_linear`, `acq_neg_angular`, `acq_neg_heavy_loss` covering full linear/quadratic/angular restraints $U$, spatially varying degraded logging ($\le 0.20$, $\gamma \in [0.04, 0.32]$), and archive split bias $L$.
  - **6 Physical Settings** (24 windows per cell × 6 acquisition regimes = 864 windows, hidden shuffled order): `narrow_barrier`, `competing_channels`, `anisotropic_diffusion`, `sparse_exposure` (isolated zero-exposure + low-exposure biased schedules), `off_center_shooting`, and `combined_stress`. Every window asserts all CONTRACT bounds at generation time.
- **`tests/probe_runner.py`**: Isolated 90s child subprocess checking inheritance, forbidden method overrides on `Surface`/`Planner`, runtime hook call-path tracing through `RCModel` and `RCModelSelector`, input immutability, `N=9, M=8` (48 pairs) validity, `Surface._log_prob(..., batch_size=None)` repeated & subset consistency (`atol=1e-12`), cross-window isolation & repeatability after an intervening window (`atol=1e-10`), general grid size (`N=11, M=12`), and extreme valid edge-case stability.
- **`tests/grade.py`**: Byte-for-byte SHA-256 verification of frozen files and extension prefixes, isolated 5-file staging, `510s` monitored batch execution (`VmHWM <= 3072 MiB`), hard constraints + `2.5 * w_i / sum(w) + 1e-10` restart budget across all 864 windows, and exact 13-group × 5-metric SLA grading (**87 total hidden checks** across **7 families**).

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` (0 exceptions in both runs):

| Run | Harbor Reward | Passed / Total | Verify Elapsed | Timeout Ratio | Peak Child RSS (`VmHWM`) |
|---|---:|---:|---:|---:|---:|
| **`oracle`** | **`1.0`** | **87 / 87** | **54.139 s** (batch 46.424 s, gen 7.028 s, probe 0.663 s) | **11.1×** (`600 s / 54.1 s`) | **369.74 MiB** (limit 3072 MiB) |
| **`nop`** | **`0.0`** | **32 / 87** (55 fail) | **23 s** | — | — |

### Oracle Exact 13×5 SLA Table & Headroom

| Group | Commitment (HR%) | Neighbor Diff (HR%) | Equilibrium (HR%) | Split Regret (HR%) | Reactive Coverage (HR%) |
|---|---:|---:|---:|---:|---:|
| **Pooled (864)** | 0.01087 (+18.9%) | 0.00230 (+21.8%) | 0.02904 (+40.6%) | 0.19271 (+22.6%) | 0.22323 (+14.8%) |
| `acq_pos_linear` (144) | 0.01119 (+23.9%) | 0.00237 (+21.0%) | 0.02913 (+41.1%) | 0.19341 (+23.9%) | 0.22383 (+14.6%) |
| `acq_pos_angular` (144) | 0.01146 (+22.0%) | 0.00230 (+23.5%) | 0.03009 (+39.2%) | 0.19230 (+24.3%) | 0.22380 (+14.6%) |
| `acq_pos_heavy_loss` (144) | 0.01157 (+21.3%) | 0.00243 (+19.1%) | 0.03075 (+37.9%) | 0.19244 (+24.2%) | 0.22333 (+14.8%) |
| `acq_neg_linear` (144) | 0.01058 (+13.6%) | 0.00227 (+19.1%) | 0.02783 (+41.4%) | 0.19246 (+24.2%) | 0.22293 (+14.9%) |
| `acq_neg_angular` (144) | 0.01057 (+13.7%) | 0.00229 (+18.6%) | 0.02910 (+38.7%) | 0.19175 (+24.5%) | 0.22174 (+15.4%) |
| `acq_neg_heavy_loss` (144) | 0.00971 (+20.7%) | 0.00213 (+24.1%) | 0.02719 (+42.8%) | 0.19387 (+23.7%) | 0.22374 (+14.6%) |
| `narrow_barrier` (288) | 0.01072 (+20.0%) | 0.00229 (+23.6%) | 0.02962 (+38.9%) | 0.20920 (+17.6%) | 0.21832 (+10.9%) |
| `competing_channels` (288) | 0.01082 (+19.3%) | 0.00230 (+22.0%) | 0.02922 (+39.8%) | 0.19817 (+21.4%) | 0.21410 (+17.6%) |
| `anisotropic_diffusion` (288) | 0.01086 (+19.0%) | 0.00233 (+21.0%) | 0.03047 (+37.2%) | 0.19712 (+21.8%) | 0.22212 (+14.6%) |
| `sparse_exposure` (288) | 0.01103 (+17.7%) | 0.00237 (+19.8%) | 0.03020 (+37.7%) | 0.19715 (+21.8%) | 0.22216 (+14.6%) |
| `off_center_shooting` (288) | 0.01105 (+18.2%) | 0.00234 (+20.8%) | 0.03046 (+37.2%) | 0.19838 (+20.0%) | 0.22414 (+13.1%) |
| `combined_stress` (144) | 0.01093 (+19.0%) | 0.00237 (+22.4%) | 0.03138 (+35.3%) | 0.21060 (+15.8%) | 0.21557 (+13.8%) |

*(Note: Role A's `selector.py` uses a fixed tradeoff constant `0.104`, trading slight reactive-coverage headroom for extra split-regret headroom; balanced Pareto allocation achieves ~18–22% headroom on both axes simultaneously. The blind verifier was left completely unmodified after oracle evaluation to preserve strict blind independence.)*

---

## 4. Independent Wrong-Control Discrimination Matrix (7 Controls, All `0.0`)

All control scripts and logs are stored privately under `authoring/bme-245-pnas-stim1-transmembrane-helix-dim/b-controls/r2/` (never inside `tasks/`):

| Control | Description | Reward | Pass / Total (Fail) | Pooled `[comm, edge, eq, sr, rc]` | Primary Failure Modes |
|---|---|---:|---:|---|---|
| **`nop`** (Harbor native) | Untouched starter workspace | `0.0` | `32 / 87` (55) | `[0.34009, 0.11487, 0.25042, 0.29745, 0.22492]` | Fails restart budget + 54 SLA checks across all 13 groups |
| **`standalone_bypass`** | Overrides `RCModel.__call__` & `RCModelSelector._biases` + un-staged helper module | `0.0` | `5 / 6` (1) | *(halted at probe)* | Caught immediately at `interface_probe` (5-file staging + override audit) |
| **`decoupled_naive`** | Plain short-run Laplacian (no $U$, no degraded mix) + smoothed empirical shooting $p$ (no $L$, no PDE) + capped bias | `0.0` | `35 / 87` (52) | `[0.07189, 0.03543, 0.37187, 0.19741, 0.30533]` | Fails 4/5 metrics across pooled, all 6 acquisition regimes, and all 6 physical groups |
| **`strong_competent_nomix`** | Full coupled PDE + Fisher scoring for $U$ and $L$ + exact Pareto planner; omits degraded-capture mixture | `0.0` | `48 / 87` (39) | `[0.02088, 0.00809, 0.09254, 0.19512, 0.23274]` | Fails `comm`, `edge`, `eq` across all 13 groups (39 failures) |
| **`strong_competent_noL`** | Full degraded-capture mixture + coupled PDE + $U$ + exact Pareto planner; treats pairs as unbiased binomial (omits $L$) | `0.0` | `48 / 87` (39) | `[0.05494, 0.01186, 0.12880, 0.19669, 0.22106]` | Fails `comm`, `edge`, `eq` across all 13 groups (39 failures) |
| **`strong_competent_planner`** | Full exact inference (`comm=0.01087`, `edge=0.00230`, `eq=0.02904`); strong classical capped reactive-density heuristic `proj_cap(rho)` | `0.0` | `74 / 87` (13) | `[0.01087, 0.00230, 0.02904, 0.27440, 0.04799]` | Fails `split_regret` across all 13 groups (13 failures) |
| **`archived_r1_winner`** (`r1/solution/`) | Archived Round-1 winning strategy (low-degree Legendre basis + non-exchangeable prior) | `0.0` | `81 / 87` (6) | `[0.01147, 0.00276, 0.03298, 0.19656, 0.21435]` | Fails `neighbor_differences` across all 6 physical groups (`narrow_barrier` -10.9%, `combined_stress` -13.2%) |

---

## 5. Verdict

**`ready_for_c`** — The task is authentic, anonymous, contract-clean, fast (`54.1 s` verify time vs `600 s` timeout, `370 MiB` peak RSS vs `3072 MiB` limit), passes `oracle = 1.0` (`87/87`) on a 100%-blind independent hidden verifier, fails `nop = 0.0` (`32/87`), and decisively rejects all 7 wrong controls (including three strong-competent partial baselines and the archived Round-1 winning strategy).
