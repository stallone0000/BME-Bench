# Role B Independent Blind Verification Report — `bme-236-bioinformati-molpif-a-parameter-in` (Round 2)

## 1. Blind Pre-Check & Authenticity Audit
Before inspecting `solution/` or any private authoring reports, we audited exclusively the public task surface (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`):

- **SHA-256 Integrity**: All 10 public files matched the digests published in `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or our newly authored `tests/**`.
- **Base Image & Root Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and stays fully offline (`cpus=2`, `memory_mb=4096`, `gpus=0`).
- **Real-BME-Systems Authenticity**: Grounded directly in the upstream molecular BFN / parameter-interpolation-flow codebase (`core.models.bridge.BFNBase`, `dirichlet_kl_batch`, `core.models.common.GaussianSmearing`, `core.models.typeset.MAP_ATOM_TYPE_AROMATIC_TO_INDEX`, `core.models.model.ScoreModel`), with no regression to a toy puzzle or generic `model.fit()`.
- **Contract Clarity**: `CONTRACT.md` defines unambiguous observation laws (continuous/discrete BFN parameter interpolation with `v = 0.009^t`, `r^-6` dwell-weighted effective distance restraints on `[-2.5, 2.5]`, absorbing first-contact Markov kinetics with `0.70/0.30` readout mixture, piecewise-linear 16-channel instrument drift over 1–3 intervals of length `>= 3` with missingness and 12x entrywise/whole-standard contamination), exact conservation tolerances (`2e-6`), exact 25 quantitative ceilings, dispatch/replay/serialization contracts, and resource budgets.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-236-bioinformati-molpif-a-parameter-in/tests/`)

The verifier runs natively inside Harbor 0.28.0's `main` container (no `tests/Dockerfile`), compiles its exact potential-shifted Held-Karp DP engine (`dp_exact.c`) into a temporary directory cleaned via `trap cleanup EXIT`, and executes candidate code in fresh isolated `python3 -I` subprocesses communicating over a `socket.socketpair()` (one case in flight at a time to enforce zero cross-case leakage and low memory overhead):

| File | Role |
|---|---|
| `tests/test.sh` | Entrypoint (`chmod +x`), temp-dir setup & `trap cleanup EXIT`, `-O3 -Wall -Wextra` compile of `dp_exact.c`, crash-safe fallback writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |
| `tests/dp_exact.c` | Warning-free C exact potential-shifted Held-Karp DP computing exact `logZ`, unary marginals `M[h,i,a]`, and exact pairwise bond marginals `muB[i,j]` for `2 <= N <= 14` with zero overflow/false underflow (verified against brute-force `H * N!` enumeration to `5.6e-16` and against Role A's exact DP to `2.55e-15`). |
| `tests/workloads.py` | Independent deterministic generator for 20 adversarial calibrated checks (6 physical/mathematical sub-regimes) and 4 unlabelled drifted acquisition populations (`Early`, `Balanced`, `Late`, `Split`, `1,280` scans each = `5,120` shuffled drifted scans across `7 <= N <= 14`, `1 <= H <= 5`, `1–3` drift segments). |
| `tests/worker.py` | Isolated `python3 -I` worker with `/workspace` first on `sys.path`; supports `--mode dispatch` (subclass dispatch & `GaussianSmearing` contact propagation probe) and `--mode stream` (case-by-case `ScoreModel().reconstruct(case)` + `.npy` `allow_pickle=False` serialization size & peak RSS tracking). |
| `tests/verify_main.py` | Orchestrates all 7 hidden families (57 top-level graded checks covering 5,140 main cases + 24 reverse-replay cases + 3 dispatch probes), computes exact posterior targets `M`, `muB`, `muX..F`, `VX..F`, `W`, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |

### Hidden Verification Families (7 Families, 57 Graded Checks)
1. **`integrity_and_contract` (3 checks)**: Exact SHA-256 digests of `bridge.py`, `common.py`, and the 1,548-byte prefix of `model.py` through `    def interdependency_modeling(`.
2. **`dispatch_and_upstream_probe` (1 check, 3 multi-scale probes)**: Fresh `python3 -I` process (`<= 45s`, `<= 3072 MiB`), `issubclass(ScoreModel, BFNBase)`, exact method signatures, subclass overriding `interdependency_modeling` and `sample` verifying call order, `GaussianSmearing` contact agreement `< 1e-11`, and unchanged passthrough of `mass`, `bonds`, and returned arrays.
3. **`calibrated_exact_posterior` (20 checks across 6 adversarial sub-families)**:
   - `ref_dim_bounds` (3): minimal `N=2, L=3, H=1, P=1`; maximal `N=14, L=80, H=5, P=24`; large high-entropy `N=12, L=64, H=4, P=18`.
   - `ref_graph_topology` (3): zero free-free bonds (`G[:N,:N] == 0`); 3 disconnected free sites; dense bicyclic free fragment.
   - `ref_restraint_support` (3): knife-edge `|r| = 2.495` (valid) vs `2.510` (forbidden decoy); infeasible trajectory pruning despite high prior (`H=4`, 2 pruned); identical epoch-3 `xyz` separated purely by epoch 0–2 `r^-6` effective distance `d_eff`.
   - `ref_traj_multiplicity` (2): duplicate identical-coordinate trajectories with unequal priors (`0.2/0.8`); `H=5` duplicate + skewed prior.
   - `ref_contact_kinetics` (3): distant pocket (`~55 Å`, `lambda == 0` guard against `0/0 = NaN`); identical `xyz` and `d_eff` separated solely by multi-epoch pocket-contact `readout`; competing pocket centers with extreme skewed dwell.
   - `ref_bfn_extremes` (6): `t=0.04` & `t=0.32` (tiny positive `Q`); extreme origin offset near `(+82, -84, +86) Å` at `scale=4.0`; all 13 `typeset.py` classes (`N=13`); symmetric repeated-type high-ambiguity ligand; `scale=1.5` minimal scale.
4. **`drifted_conservation_and_support` (4 population aggregates over 5,120 scans)**: Finite `float64` in `[-1e-9, 1+1e-9]`, all 6 mass/bond conservation invariants `<= 2e-6`, integer particle permutations, strict `|r| <= 2.5` restraint support on all `40,960` returned trajectories, and `.npy` (`allow_pickle=False`) serialization `<= 1,048,576` bytes.
5. **`quantitative_slas_25_limits` (25 checks)**: Exact evaluation of `X`, `Y` (unrenormalized Dirichlet KL), `B`, `R`, and `F` (with identity terms `U = 0.15 ||mass - M||^2`, `W = 0.05 sum M(1-M)`) across `Pooled`, `Early`, `Balanced`, `Late`, and `Split` against the 25 inclusive ceilings in `CONTRACT.md`.
6. **`reverse_replay_determinism` (1 check over 24 scored cases)**: Second fresh `python3 -I` worker (`<= 60s`, `<= 3072 MiB`) replaying 24 drifted cases (6 per population) in reverse relative order; enforces identical integer particle multiset and `max_abs_diff <= 1e-12` on `mass` and `bonds`.
7. **`resource_and_runtime_budgets` (3 checks)**: Wall-clock and peak RSS (`VmHWM`/`ru_maxrss <= 3072 MiB`) limits on dispatch (`<= 45s`), main (`<= 500s`), and replay (`<= 60s`) workers.

---

## 3. Discrimination Controls & Native Harbor 0.28.0 Double Baseline

All private controls live under `authoring/bme-236-bioinformati-molpif-a-parameter-in/b-controls/r2_blind/` (never inside `tasks/`). Every wrong control — including three independent strong-competent baselines and the archived Round 1 winning agent (`r1_winner`) — scored **`0.0`**:

| Submission / Control | Reward | Pass/Total | Calibrated (20) | SLAs (25) | `X_pool` (<=0.1415) | `Y_pool` (<=0.1630) | `B_pool` (<=0.1710) | `R_pool` (<=0.1545) | `F_pool` (<=0.0845) | Verify Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`harbor_oracle` (native Harbor)** | **`1.0`** | **`57/57`** | `20/20` | **`25/25`** | **`0.1059`** | **`0.1050`** | **`0.0903`** | **`0.0673`** | **`0.0643`** | `93.4s` |
| `harbor_nop` (native Harbor) | `0.0` | `5/35` | `0/1` | `0/25` | N/A | N/A | N/A | N/A | N/A | `1.1s` |
| `standalone_bypass` (Control 2) | `0.0` | `4/57` | `0/20` | `0/25` | N/A | N/A | N/A | N/A | N/A | `34.9s` |
| `decoupled_static_drift` (Control 3: exact DP + 1-seg robust EM + herding) | `0.0` | `38/57` | `20/20` | `6/25` | `0.2897` | `0.1702` | `0.1874` | `0.1875` | `0.2159` | `72.6s` |
| `strong_rowwise_robust` (Control 4a: exact DP + per-row robust reg + herding) | `0.0` | `42/57` | `20/20` | `10/25` | `0.1760` | `0.1720` | `0.1586` | `0.1099` | `0.1298` | `86.5s` |
| `strong_segmented_wls` (Control 4b: exact DP + 1..3-seg WLS + herding) | `0.0` | `34/57` | `20/20` | `2/25` | `0.2470` | `0.2724` | `0.2582` | `0.1551` | `0.1985` | `97.2s` |
| `strong_em_iid_sample` (Control 4c: exact DP + 1..3-seg EM + i.i.d. sample) | `0.0` | `42/57` | `20/20` | `10/25` | `0.2128` | `0.1469` | `0.1847` | `0.1368` | `0.1094` | `284.4s` |
| `r1_winner` (Archived Round 1 Harbor winner) | `0.0` | `32/57` | `20/20` | `0/25` | `1.5670` | `0.3008` | `0.3694` | `0.8718` | `1.0391` | `155.7s` |

### Native Harbor `oracle` Full 25-Limit Headroom & Resource Table

- **Harbor `oracle` job**: `0` exceptions, `reward = 1.0`, total Harbor job time `1m 54s`, verifier wall time **`93.38s`** (`600.0 / 93.38 = 6.43x >= 4x` safety margin!).
- **Harbor `nop` job**: `0` exceptions, `reward = 0.0`, total Harbor job time `16s`.
- **Worker budgets (`oracle`)**:
  - Dispatch probe: `1.60s` (`<= 45s`), peak RSS `496.3 MiB` (`<= 3072 MiB`).
  - Main worker (5,140 cases): `92.12s` (`<= 500s`), peak RSS `1037.9 MiB` (`<= 3072 MiB`).
  - Reverse replay (24 cases): `1.22s` (`<= 60s`), peak RSS `596.3 MiB` (`<= 3072 MiB`), `24/24` exact particle multiset match, `max_mass_diff = 0.000e+00`, `max_bonds_diff = 0.000e+00`.
  - Calibrated exact posterior (20/20): `max_mass_err = 2.55e-15`, `max_bonds_err = 2.28e-15` (`<= 2e-6`).

| Axis | Pooled (Ceil) | Early (Ceil) | Balanced (Ceil) | Late (Ceil) | Split (Ceil) |
|---|---:|---:|---:|---:|---:|
| **Coordinate X** | `0.1059` (`+25.2%` vs `0.1415`) | `0.0993` (`+22.7%` vs `0.1285`) | `0.1148` (`+20.9%` vs `0.1450`) | `0.0903` (`+37.9%` vs `0.1455`) | `0.1191` (`+22.1%` vs `0.1530`) |
| **Type Y** | `0.1050` (`+35.6%` vs `0.1630`) | `0.0896` (`+42.6%` vs `0.1560`) | `0.1174` (`+29.3%` vs `0.1660`) | `0.0827` (`+50.2%` vs `0.1660`) | `0.1301` (`+23.9%` vs `0.1710`) |
| **Bond B** | `0.0903` (`+47.2%` vs `0.1710`) | `0.0793` (`+52.2%` vs `0.1660`) | `0.0999` (`+42.3%` vs `0.1730`) | `0.0730` (`+57.8%` vs `0.1730`) | `0.1093` (`+39.0%` vs `0.1790`) |
| **Contact R** | `0.0673` (`+56.4%` vs `0.1545`) | `0.0633` (`+56.4%` vs `0.1450`) | `0.0744` (`+52.9%` vs `0.1580`) | `0.0560` (`+64.3%` vs `0.1570`) | `0.0756` (`+54.2%` vs `0.1650`) |
| **First contact F** | `0.0643` (`+23.9%` vs `0.0845`) | `0.0583` (`+31.8%` vs `0.0855`) | `0.0649` (`+23.6%` vs `0.0850`) | `0.0542` (`+25.3%` vs `0.0725`) | `0.0799` (`+18.0%` vs `0.0975`) |

- **Minimum oracle headroom across all 25 limits**: **`+18.01%`** (`>= 15%`), with binding axes sitting squarely in the `18%–25%` fair headroom band.
- **Docker hygiene**: Temporary verification image `bmebench-b-bme-236-bioinformati-molpif-a-parameter-in:verify` removed; zero orphaned containers remain.

## 4. Verdict
**`ready_for_c`** — All Role B independent blind verification, anti-bypass, discrimination control (7/7 wrong controls failed, including 3 strong baselines and archived `r1_winner`), and native Harbor 0.28.0 double-baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions) requirements passed cleanly.
