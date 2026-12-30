# Role B Independent Blind Grader & Real-BME-Systems Verification Report

**Task ID:** `bme-236-bioinformati-molpif-a-parameter-in`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu` (CPU offline inference inside `bmebench-base-compbio-gpu:arm64`)  
**Status:** **`ready_for_c`**

---

## 1. Strict Blind Pre-Check & Real-BME-Systems Audit

All pre-checks were performed reading **only** agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`), with **zero inspection of `solution/`** throughout verifier design, implementation, and wrong-control testing:

| Pre-Check | Verdict | Evidence |
|---|---|---|
| Day-1 Anonymity & Zero Provenance Leaks | **PASS** | Full grep + manual audit of `instruction.md`, `task.toml`, `environment/**`, and `tests/**`; zero paper/author/venue/DOI/arXiv/GitHub/local-host/path/mirror leaks. |
| Public SHA-256 Digest Consistency | **PASS** | All 10 files match `PUBLIC-HANDOFF.md` SHA-256 digests identically. |
| Prior Contract Contradiction Repair | **PASS** | `environment/CONTRACT.md` now specifies `exp(-0.5 * (d - 3.5)^2)`, matching digest-locked `core/models/model.py` (`GaussianSmearing().double()(dist)[:, 10]`, `offset[10] == 3.5`), 168 cases/group, and `0.0625` max group Type Y error. |
| Base Image & Root User (`Dockerfile`) | **PASS** | Uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`. |
| Real-BME-Systems Authenticity | **PASS** | Integrates directly into upstream `ScoreModel(BFNBase)` / `GaussianSmearing` / `MAP_ATOM_TYPE_AROMATIC_TO_INDEX` (`core/models/`). |

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Implemented cleanly in `tasks/bme-236-bioinformati-molpif-a-parameter-in/tests/` without any separate `tests/Dockerfile` or binary archives:

- **`exact_dp.cpp`**: Exact positive-only permanent DP using $O(N^3)$ Hungarian dual scaling (guaranteeing $w_{h,i,a} \in [0, 1]$ and $\text{perm}(W_h) \in [1, N!]$ with zero overflow, underflow, or cancellation even for `simplex` entries down to `1e-300`) combined with Walecki Hamiltonian path decomposition ($\lceil N/2 \rceil$ row orderings covering all $\binom{N}{2}$ pairs as adjacent steps) to compute exact conditional `mass[H, N, N]` and `bonds[N, N]` to machine precision (`< 2e-14` verified against brute-force $N!$ enumeration).
- **`build_suite.py`**: Deterministically generates **12 hidden structural-biology groups × 168 cases = 2,016 independent cases** from 30 diverse drug-like & heterocyclic scaffolds embedded with RDKit ETKDGv3 + MMFF94 (covering all 13 `typeset.py` element/aromaticity classes, random SO(3)+translation rigid frames, random atom orderings, anchored scaffolds with torsional multi-conformer poses, and realistic receptor binding pockets). Cases are presented to the worker in a fixed shuffled stream across all 12 groups so order carries zero group signal.
- **`worker.py`**: Runs in Python isolated mode (`python3 -I`) with `/workspace` inserted at `sys.path[0]`, enforces the 500s wall-clock budget, checks per-case uncompressed `.npy` serialization `<= 1 MiB`, tracks peak RSS (`<= 3 GiB`), and runs an anti-bypass runtime audit verifying `issubclass(ScoreModel, BFNBase)`, unmodified `ScoreModel.reconstruct` (`co_firstlineno == 27`, calling `GaussianSmearing`, `interdependency_modeling`, and `sample`), intact method signatures, and a live subclass dispatch spy confirming exact `contacts` (`exp(-0.5 * (d - 3.5)^2)`) propagation.
- **`grade.py` & `test.sh`**: Fresh temp directory with `trap cleanup EXIT`, initializes `reward.txt` to `0.0`, evaluates all 16 check families (63 structured checks across 2,016 cases + 24 reversed-order determinism audit cases), and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.

### Hidden Families (16 Families, 63 Structured Checks, 2,016 Cases)

| Family | Scope / Adversarial Regime | Mandatory Checks |
|---|---|---|
| `integrity_and_antibypass` | Protected digests (`bridge.py`, `common.py`, `model.py` prefix), isolated worker exit 0, `BFNBase` & `reconstruct` spy, `<= 500s`, `<= 3 GiB` RSS, `<= 1 MiB/case` serialization | 8 checks |
| `hard_invariants_and_exact_posterior` | All 2,016 cases finite float64 in `[-1e-9, 1+1e-9]`, exact `mass` & `bonds` within `2e-6`, valid integer `poses` in `[0, H)` & permutation `labels` of `0..N-1`; 14 embedded boundary cases (`N=2`, `N=3`, `N=14/H=5/P=24`, `P=1`, `t=0.04/scale=1.5`, `t=0.32/scale=4.0`, `simplex=1e-180`, zero-edge isolated free set, exact-tie identical poses, `±78 Å` frame) | 2 checks |
| `determinism_and_order_independence` | Second fresh `python3 -I` process on 24 multi-group & boundary cases in **reversed order** (`max_diff <= 1e-12`, identical sorted particle multisets) | 1 check |
| `G01_core_balanced` (168 cases) | Heavy-atom side-chain/fragment completions (`N=8..12, H=2..3, P=8..16, t=0.05..0.12, s=2.5..3.6`) | `X, Y, B, R` group SLAs |
| `G02_large_n_stress` (168 cases) | High-dimensional combinatorics (`N=11..14, H=2..4, P=10..18`, includes `N=14, H=5, P=24` max boundary) | `X, Y, B, R` group SLAs |
| `G03_multipose_torsion` (168 cases) | Multi-conformer torsional ensembles (`H=4..5, N=8..12, P=10..18`) | `X, Y, B, R` group SLAs |
| `G04_single_pose_graph` (168 cases) | Single-pose rigid scaffold (`H=1, N=8..13`), pure bijection + graph + simplex coupling | `X, Y, B, R` group SLAs |
| `G05_disconnected_sites` (168 cases) | Disconnected multi-site free masks (2–3 separate pockets + 2 isolated zero-free-edge boundary cases) | `X, Y, B, R` group SLAs |
| `G06_high_noise_early_t` (168 cases) | Early-diffusion low-SNR regime (`t=0.04..0.08, s=1.5..2.5`, includes exact `t=0.04, s=1.5` boundary) | `X, Y, B, R` group SLAs |
| `G07_late_t_tiny_simplex` (168 cases) | Late-diffusion high-type-SNR & wide-scale (`t=0.16..0.32, s=3.4..4.0`, includes `t=0.32, s=4.0` & `1e-180` simplex entries) | `X, Y, B, R` group SLAs |
| `G08_dense_pocket` (168 cases) | Buried receptor pocket (`P=18..24`, dense 2.6–4.8 Å shell around 3.5 Å Gaussian peak) | `X, Y, B, R` group SLAs |
| `G09_sparse_pocket` (168 cases) | Sparse pharmacophore hotspots (`P=1..4`, includes `P=1` boundary) | `X, Y, B, R` group SLAs |
| `G10_explicit_h_large_L` (168 cases) | Explicit-H & heteroatom-rich large ligands (`L=38..78`, exercising all 13 `typeset.py` channels including H and aromatic P/O/S) | `X, Y, B, R` group SLAs |
| `G11_internal_ring_core` (168 cases) | Internal linker & cyclic ring-core masks (higher free-subgraph covalent bond density) | `X, Y, B, R` group SLAs |
| `G12_extreme_frames_edges` (168 cases) | Extreme rigid frames (`±72..78 Å`), skewed priors, `N=2`/`N=3`/`N=14` boundaries, and exact-tie coincident poses | `X, Y, B, R` group SLAs |
| `pooled_quantitative_sla` | Arithmetic mean of all 12 group means (`X <= 0.00621`, `Y <= 0.0485`, `B <= 0.0382`, `R <= 0.01515`) | 4 checks |

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls + Blind Feasibility + Harbor Double Baseline)

All 6 independent wrong controls (stored privately in `authoring/.../b-controls/`, never inside `tasks/`) scored **`0.0`**, while both our completely independent blind SA feasibility solver and the native Harbor `oracle` scored **`1.0`** (`63/63`):

| Control / Candidate | Reward | Checks Pass/Total | Pooled `X` (`<=0.00621`) | Pooled `Y` (`<=0.0485`) | Pooled `B` (`<=0.0382`) | Pooled `R` (`<=0.01515`) | Worker Time | Failure Mode / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Control 1: `nop`** (untouched starter) | **`0.0`** | 4 / 23 | — | — | — | — | 1.1 s | `NotImplementedError` |
| **Control 2: `standalone-bypass`** (replaces `ScoreModel.reconstruct`) | **`0.0`** | 2 / 23 | — | — | — | — | 0.9 s | Caught by `model_py_prefix_digest` & `upstream_bfn_and_reconstruct_path` |
| **Control 3a: `decoupled-x-only`** (exact Walecki DP + SA optimizing X only) | **`0.0`** | 24 / 63 | 0.00315 | 3.24e+06 | 0.17770 | 0.10750 | 40.0 s | Fails `Y, B, R` across all 12 groups + pooled (39 fails) |
| **Control 3b: `exact-iid-posterior`** (exact DP + 8 exact ancestral draws) | **`0.0`** | 11 / 63 | 0.12576 | 0.12227 | 0.12491 | 0.12630 | 31.1 s | Fails all 4 axes at `~1/8 = 0.125` (52 fails) |
| **Control 4a: `strong-greedy-marginal`** (exact DP + pose apportionment + marginal-guided Hungarian) | **`0.0`** | 13 / 63 | 0.06403 | 0.12471 | 0.13795 | 0.05498 | 7.7 s | Fails all 4 pooled SLAs & 12 groups (50 fails) |
| **Control 4b: `strong-single-start-2opt`** (exact DP + marginal Hungarian + full 4-objective C++ 2-opt + pose switches) | **`0.0`** | 54 / 63 | 0.00577 | 0.04801 | **0.04517** | **0.01567** | 11.8 s | Fails **2 competing axes** (`pooled_B`, `pooled_R`) + **7 distinct groups** (`G01_B, G02_B, G03_B, G04_B, G06_B, G08_R, G10_B`) |
| **Blind Feasibility Check (`blind-sa45k-2r`)** (built blindly from `CONTRACT.md`) | **`1.0`** | 63 / 63 | 0.00413 | 0.04344 | 0.03700 | 0.01374 | 90.6 s | Confirms solvability from spec alone without reading `solution/` |
| **Harbor 0.28.0 `nop`** | **`0.0`** | 4 / 23 | — | — | — | — | 1.1 s | `0` Harbor exceptions; total verify `4.13 s` |
| **Harbor 0.28.0 `oracle`** | **`1.0`** | **63 / 63** | **0.00527** | **0.03583** | **0.02988** | **0.01213** | **22.1 s** | `0` Harbor exceptions; total verify **`31.82 s`** |

---

## 4. Native Harbor 0.28.0 Double Baseline: Runtime, Accuracy & Oracle Headroom

- **Harbor `oracle` job:** `reward = 1.0`, `0` exceptions, total verifier wall time **`31.82 s`** (worker `22.12 s`), peak worker RSS **`539.0 MiB`** (`<= 3072 MiB`), max per-case serialized output **`10,400 bytes`** (`<= 1 MiB`), `verifier.timeout_sec = 600.0` (**`18.86×` timeout margin**, far exceeding `>= 4×`).
- **Exact posterior accuracy (`oracle` vs independent C++ Walecki DP across all 2,016 cases):**
  - `max |mass - exact_mass| = 4.108e-15` (vs `2e-6` limit)
  - `max |bonds - exact_bonds| = 9.825e-15` (vs `2e-6` limit)
  - Reversed-order 24-case determinism audit: `0` mismatches (`max_mass_diff = 0.0`, `max_bonds_diff = 0.0`).
- **Harbor `nop` job:** `reward = 0.0`, `0` exceptions, verifier wall time `4.13 s`.

### Oracle Quantitative Headroom Table (Every Continuous SLA `>= 15%` Headroom!)

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst Group Oracle | Group Limit | Worst-Group Headroom | Worst Group |
|---|---:|---:|---:|---:|---:|---:|---|
| Coordinate `X` | `0.00527` | `0.00621` | **`+15.09%`** | `0.00600` | `0.00875` | **`+31.45%`** | `G10_explicit_h_large_L` |
| Type `Y` | `0.03583` | `0.04850` | **`+26.12%`** | `0.04482` | `0.06250` | **`+28.29%`** | `G12_extreme_frames_edges` |
| Bond `B` | `0.02988` | `0.03820` | **`+21.77%`** | `0.03423` | `0.04580` | **`+25.26%`** | `G02_large_n_stress` |
| Contact `R` | `0.01213` | `0.01515` | **`+19.96%`** | `0.01456` | `0.01875` | **`+22.37%`** | `G08_dense_pocket` |

All temporary Docker verify images (`bmebench-b-bme-236-bioinformati-molpif-a-parameter-in:verify`) and containers have been cleaned up. Task is verified and ready for Role C.
