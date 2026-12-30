# Role B Independent Blind Verifier Report — `bme-214-bioinformati-cabs-flex-standalone` (Round 2)

## 1. Pre-Check & Authenticity Audit
- **Blind Independence**: All verifier code, independent float64 reference physics, and synthetic 3D C-alpha conformational ensembles were designed and implemented solely from the public surface (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 hashes of all 10 public files against `PUBLIC-HANDOFF.md` (10/10 exact matches). Full regex scan over `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title/author/venue/DOI/arXiv/GitHub/upstream-name/username/hostname/mirror leaks.
- **Container & Real-BME-Systems Authenticity**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` with default root user (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`). The task preserves the real coarse-grained protein trajectory analysis pipeline (`Trajectory.superimpose_to`, `utils.kabsch`, `ContactMapFactory.mk_dmtx` / `mk_cmtx`, `Clustering.representatives`, and two-pass pulse-labeling / dual-channel competitive capture / contact-dependent Markov relaxation).
- **Contract Integrity**: Verified algebraic equivalence of `environment/pipeline.py`, `environment/cmap.py`, `environment/utils.py`, and `environment/trajectory.py` against `CONTRACT.md` with zero contradictions or undocumented traps.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
Four self-contained files under `tasks/bme-214-bioinformati-cabs-flex-standalone/tests/`:
- `test.sh`: Executable entrypoint enforcing single-thread BLAS/OMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`), isolated temporary staging directory with `trap cleanup EXIT`, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output on any failure or crash.
- `reference_physics.py`: Independent float64 implementation of weighted Kabsch rigid alignment, strict `< cutoff` contact maps, two-pass irreversible pulse labeling + competitive untagged/tagged (`3 sqrt(b)`) capture via `brentq` + contact-Hamming reversible relaxation, weighted structural profiles `(M, A, D, H)`, full `1e-7` reconstruction verification, `1e-9` replica inventory conservation, and the 5-axis dimensionless squared error metrics.
- `workloads.py`: Deterministic, seed-fixed biophysical generators applying independent proper `SO(3)` rotations and translations to every frame across interface/edge cases, direct profile invariant cases, and four distinct 128-trajectory protein fold regimes (512 scored trajectories total).
- `run_verifier.py`: Orchestrates 9 hidden families (54 recorded checks):

| Family | Checks | Scope |
| --- | ---: | --- |
| `F1_integrity_and_staging` | 8 | Exact SHA-256 of fixed `pipeline.py`, `utils.py`, `cmap.py`; exact prefix SHA-256 up to `# EDIT BELOW\n` of `cluster.py`, `trajectory.py`; isolated 5-module staging outside `/workspace`; silent imports; original class method bindings. |
| `F2_live_execution_and_immutability` | 3 | Transparent call-count & stage-ordering wrappers proving live execution through `superimpose_to` (1x), `kabsch` (Fx), `mk_dmtx` (Fx), `mk_cmtx` (Fx), `representatives` (1x), `reduce` (1x), `fractions` (trailing), `profiles` (trailing), silent stdout, and strict read-only input immutability. |
| `F3_direct_profiles_invariants` | 4 | Direct `Trajectory.profiles` calls on 4–10 frame single/multi-replica arrays with sparse/one-hot weights, stationary sites (`|A|, |D| <= 1e-10`), `A >= -1e-12`, symmetry `<= 1e-9`, PSD `>= -1e-8`, Jensen `A^2 - diag(D) <= 1e-9`, and rigid-motion equivariance/invariance `<= 1e-7`. |
| `F4_interface_edges_and_determinism` | 9 | Boundary interface tests (`N=8, F=6, k=3`; `k==R==4`; extreme replica mass skew `[0.85, 0.12, 0.025, 0.005]`; extreme affinity `[1e-6, 1e6]` with `S=6`; `N=80, F=200, k=30`; `F=300, k=40`; exact `d == cutoff` boundary) + cross-case determinism `<= 1e-12`. |
| `F5_regime0_hinge_cleft` | 6 | 128 trajectories: two-domain helix-turn-helix cleft (`N=20..31, R=2..3, k=16..19`) with 6 collective modes, 3 basins, hinge/twist/shear motions; validity/reconstruction + 5 regime SLAs. |
| `F6_regime1_beta_allostery` | 6 | 128 trajectories: antiparallel 3-strand beta-sheet + allosteric loop (`N=18..29, R=2..4, k=15..18`), skewed replica populations, contact-coupled affinity selectivity; validity/reconstruction + 5 regime SLAs. |
| `F7_regime2_bundle_fraying` | 6 | 128 trajectories: 3-helix bundle with frayed N/C termini (`N=24..37, R=2..3, k=16..19`), strongly heterogeneous fitting confidence (`0.15` termini vs `~1.0` core), staggered `S=3..5` probe/capture; validity/reconstruction + 5 regime SLAs. |
| `F8_regime3_multibasin_trap` | 6 | 128 trajectories: compact beta-alpha-beta fold (`N=20..33, R=2..4, k=16..19`), 4 conformational basins with contact-Hamming relaxation barriers and untagged/tagged affinity flip; validity/reconstruction + 5 regime SLAs. |
| `F9_pooled_sla_and_resources` | 6 | Pooled 5-axis quantitative SLAs across all 512 trajectories + verifier peak process RSS `<= 3072 MiB`. |

## 3. Discrimination Controls Matrix (Private `b-controls/r2_controls.py`)
All five wrong controls were evaluated inside the task Docker image (`--cpus=2`, single-thread BLAS) against the frozen hidden verifier. Every control scored **`0.0`**:

| Control | Description | Reward | Pass / Fail | Pooled Pos (`<=0.0533`) | Pooled Exc (`<=0.0400`) | Pooled Cov (`<=0.0666`) | Pooled Con (`<=0.1339`) | Pooled Pro (`<=0.001112`) | Failed Families |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| `c1_nop` | Untouched starter workspace | `0.0` | `9 / 45` | `nan` | `nan` | `nan` | `nan` | `nan` | F2–F9 |
| `c2_standalone_bypass` | Monkeypatches `utils.kabsch` / bypasses upstream path | `0.0` | `15 / 39` | `nan` | `nan` | `nan` | `nan` | `nan` | F2, F4–F9 |
| `c3_decoupled_static` | Weighted k-medoids++ on `(X, C)` with cluster masses (ignores `bias` and pulse-chase-relaxation) | `0.0` | `29 / 25` | `0.120064` | `0.070878` | `0.102462` | `0.166487` | `0.098995` | F5–F9 (all 25 quant checks) |
| `c4_strong_competent_baseline` | Bug-free 2-step solver: assay-weighted joint PCA+contact+log-bias PAM medoids + exact analytical adjoint L-BFGS-B weight optimization through full 2-pass pulse-capture-relaxation + exact `profiles` | `0.0` | `29 / 25` | `0.097547` | `0.078926` | `0.100216` | `0.175133` | `0.004233` | F5–F9 (all 25 quant checks) |
| `c5_r1_winning_strategy` | Round-1 carryover: exact analytical L-BFGS-B archive optimization against untreated contact-free `fractions(u, bias, contacts=None)` | `0.0` | `29 / 25` | `0.131213` | `0.078221` | `0.114490` | `0.201877` | `0.029739` | F5–F9 (all 25 quant checks) |

Per-regime breakdown of `c4_strong_competent_baseline` confirms it fails **every single axis in every single regime**:
- `F5_regime0_hinge_cleft`: Pos `0.0960`, Exc `0.0769`, Cov `0.0981`, Con `0.1741`, Pro `0.003735` (all 5 FAIL)
- `F6_regime1_beta_allostery`: Pos `0.0966`, Exc `0.0746`, Cov `0.0997`, Con `0.1579`, Pro `0.005033` (all 5 FAIL)
- `F7_regime2_bundle_fraying`: Pos `0.0936`, Exc `0.0752`, Cov `0.0911`, Con `0.1792`, Pro `0.002808` (all 5 FAIL)
- `F8_regime3_multibasin_trap`: Pos `0.1036`, Exc `0.0883`, Cov `0.1110`, Con `0.1879`, Pro `0.004951` (all 5 FAIL)

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
Executed via native `harbor run -e docker` with `0` exceptions on both runs:
- **Harbor `nop`**: `reward.txt = 0.0`, `9/54` passed (`45` failed), `13.00s` verify time, `115.3 MiB` peak RSS.
- **Harbor `oracle`**: `reward.txt = 1.0`, `54/54` passed (`0` failed), `35.46s` verify time (`16.9x` below `verifier.timeout_sec = 600.0`), `128.33 MiB` peak RSS (`23.9x` below `3072 MiB` limit).

| Scope | Position (limit / headroom) | Excursion (limit / headroom) | Covariance (limit / headroom) | Contact (limit / headroom) | Process (limit / headroom) |
| --- | --- | --- | --- | --- | --- |
| `F5_regime0_hinge_cleft` | `0.042920` (`<=0.05385`, **20.30%**) | `0.025775` (`<=0.0408`, **36.83%**) | `0.038106` (`<=0.0679`, **43.88%**) | `0.099270` (`<=0.1369`, **27.49%**) | `0.000584` (`<=0.001130`, **48.30%**) |
| `F6_regime1_beta_allostery` | `0.042583` (`<=0.05385`, **20.92%**) | `0.024662` (`<=0.0408`, **39.55%**) | `0.036945` (`<=0.0679`, **45.59%**) | `0.082880` (`<=0.1369`, **39.46%**) | `0.000606` (`<=0.001130`, **46.34%**) |
| `F7_regime2_bundle_fraying` | `0.041105` (`<=0.05385`, **23.67%**) | `0.025370` (`<=0.0408`, **37.82%**) | `0.036407` (`<=0.0679`, **46.38%**) | `0.110535` (`<=0.1369`, **19.26%**) | `0.000442` (`<=0.001130`, **60.86%**) |
| `F8_regime3_multibasin_trap` | `0.043143` (`<=0.05385`, **19.88%**) | `0.026152` (`<=0.0408`, **35.90%**) | `0.037791` (`<=0.0679`, **44.34%**) | `0.101099` (`<=0.1369`, **26.15%**) | `0.000565` (`<=0.001130`, **49.98%**) |
| **Pooled (512 trajectories)** | **`0.042445`** (`<=0.0533`, **20.37%**) | **`0.025496`** (`<=0.0400`, **36.26%**) | **`0.037318`** (`<=0.0666`, **43.97%**) | **`0.098948`** (`<=0.1339`, **26.10%**) | **`0.000553`** (`<=0.001112`, **50.25%**) |

Every continuous axis satisfies `>= 15%` fair oracle headroom, with the binding `position` axis centered in the `19.88%–23.67%` sweet spot across all four regimes and pooled (`20.37%`), while maintaining a `1.77x–7.65x` separation between the oracle and the strong analytical-adjoint 2-step baseline (`c4_strong_competent_baseline`).

## 5. Verdict
`ready_for_c` — temporary verification Docker image (`bmebench-b-bme-214-bioinformati-cabs-flex-standalone:verify`) removed and zero orphaned containers remain.
