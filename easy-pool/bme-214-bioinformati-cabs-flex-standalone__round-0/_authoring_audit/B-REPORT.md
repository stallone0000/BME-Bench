# Role B Blind Independent Verifier Report (`bme-214-bioinformati-cabs-flex-standalone`)

## 1. Pre-Check & Blind Independence Audit

- **Strict Blindness**: Only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected before designing, implementing, calibrating, and freezing `tests/test.sh` and `tests/verify_suite.py`. `solution/` was read only after all wrong controls and the native Harbor 0.28.0 `oracle` / `nop` runs completed.
- **Day-1 Anonymity & Zero Provenance Leaks**: Scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero occurrences of paper title, authors, venue, DOI, arXiv, GitHub URLs, package names, local usernames, hostnames, shared paths, or mirror URLs.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and preserves default root user for Harbor compatibility.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream coarse-grained protein flexibility analysis pipeline (`Trajectory.superimpose_to`, weighted Kabsch in `utils.py`, `ContactMapFactory` in `cmap.py`, `Clustering.representatives`, and `pipeline.analyze`). Requires coupled multi-state population-preserving ensemble compression (`Clustering.reduce`) and exact weighted observable computation (`Trajectory.profiles`).
- **Contract Consistency**: Verified `CONTRACT.md` formulas, shapes, bounds (`8 <= N <= 80`, `1 <= R <= 4`, `1 <= T <= 100`, `6 <= F <= 300`, `2 <= S <= 6`, `3 <= k <= min(40, F - 1)`), inclusive float64 tolerances, and immutable prefix boundaries against `pipeline.py`, `utils.py`, `cmap.py`, `cluster.py`, and `trajectory.py`. Zero contradictions or ambiguities found.

## 2. Independent Hidden Verifier Architecture (`tests/`)

- **Entrypoint**: `tests/test.sh` (`chmod +x`) enforces single-threaded BLAS/OMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`), stages only the 5 permitted modules (`pipeline.py`, `utils.py`, `cmap.py`, `cluster.py`, `trajectory.py`) from `/workspace` into an isolated `mktemp -d` directory cleaned via `trap cleanup EXIT`, executes `tests/verify_suite.py`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written even on candidate crash.
- **17 Verification Families (377 Total Hidden Checks)**:
  1. `integrity_and_boundary` (15 checks): exact SHA-256 of immutable modules (`pipeline.py`, `utils.py`, `cmap.py`), exact prefix byte/SHA-256 up to `    # EDIT BELOW\n` in `cluster.py` and `trajectory.py`, presence of `Clustering.reduce` and `Trajectory.profiles` on their original classes, and pre/post-execution bytecode anti-monkeypatch verification across all 7 immutable pipeline functions.
  2. `profiles_exact_invariants` (5 checks): independent analytical checks of `Trajectory.profiles` distinguishing mean Euclidean excursion `A` from RMSF, verifying full symmetric `N x N` covariance `D` without `/3` or Bessel bias, multi-replica C-order flattening `(R, T, N, 3)`, zero-variance residue stability without NaN, large rigid translation invariance (`+1000 Å`), zero input mutation, and zero stdout.
  3. `interface_edges_and_bounds` (8 checks): minimum envelope (`N=8, R=1, T=6, F=6, S=2, k=3`), `k = F - 1`, short multi-replica (`R=4, T=2, F=8`), maximum envelope (`N=80, R=3, T=100, F=300, S=6, k=40`), extreme 1000:1 `confidence` weights with ±500 Å rigid transformations, bit-exact distance `== cutoff` contact boundary (`0.0`), extreme `1e6` dynamic range in `bias` with all-ones row placed at non-zero/last index, and `1e4` skewed `base` populations.
  4. `determinism_isolation_and_resources` (5 checks): repeat execution and reversed-order cross-case isolation (`max_diff <= 1e-12`), zero stray stdout across the suite, and peak RSS `<= 3072 MiB`.
  5–16. **12 Hidden Quantitative Regimes × 24 Independent Trajectories = 288 trajectories** (plus 48 per-regime worst-bound SLA checks):
     - `R01_helix_bend`: Alpha-helix global bending/breathing (`N=22..30`, `S=3`, `k=15..19`).
     - `R02_hairpin_zip`: Antiparallel beta-hairpin/sheet zipping (`N=22..32`, `S=4`, `k=18..22`).
     - `R03_two_domain_hinge`: Two-domain hinge with asymmetric confidence weights (`N=34..46`, `S=4`, `k=20..26`).
     - `R04_localized_loop`: Folded scaffold with localized active-site loop gating (`N=30..42`, `S=4`, `k=20..26`).
     - `R05_core_disordered_tail`: Folded core + disordered terminal tail with low tail confidence (`N=26..38`, `S=4`, `k=19..25`).
     - `R06_three_helix_shear`: Three-helix bundle inter-helix shear/breathing (`N=34..46`, `S=4`, `k=21..27`).
     - `R07_rare_basin_boost`: Highly skewed `base` (82%/12%/6%) with sharp restraints enriching rare basins (`N=24..34`, `S=4`, `k=19..25`).
     - `R08_tight_budget`: Tight compression budget (`k=12..15` out of `F=90..180`, `N=18..26`, `S=3`).
     - `R09_six_state_opposing`: Beta-barrel + flanking helix with maximum `S=6` competing restraints (`N=30..42`, `k=24..30`).
     - `R10_large_multireplica`: Large solenoid repeat fold across `R=4` replicas (`N=52..68`, `F=160..200`, `k=24..30`, wide cutoff `~9.2 Å`).
     - `R11_small_sharp`: Compact hairpin (`N=14..20`, `F=48..96`, `k=14..18`, tight cutoff `~6.4 Å`, sharp selectivity).
     - `R12_anisotropic_solenoid`: Elongated solenoid with 4 basins, `S=5`, anisotropic confidence weights (`N=34..46`, `k=24..30`).
     Every single trajectory is independently reconstructed from raw inputs (independent Kabsch alignment + contact matrix + archive observables) verifying `max_abs_err <= 1e-7` on `(M, A, D, H)`, `u > 0`, `|sum(u)-1| <= 1e-9`, distinct integer `ids`, zero input mutation, and zero stdout.
  17. `pooled_and_worst_sla` (8 checks): exact inclusive float64 checks against all 8 `CONTRACT.md` limits.

## 3. Discrimination Matrix (6 Wrong Controls + 2 Independent Passing Solvers)

All wrong-control scripts are stored privately in `authoring/bme-214-bioinformati-cabs-flex-standalone/b-controls/` (none inside `tasks/`).

| Candidate | Reward | Pass / Total | Failed Families | Pooled Pos (`<=0.0216`) | Pooled Exc (`<=0.0219`) | Pooled Cov (`<=0.0364`) | Pooled Con (`<=0.0908`) | Worst Pos (`<=0.0340`) | Worst Exc (`<=0.0368`) | Worst Cov (`<=0.0644`) | Worst Con (`<=0.1500`) | Runtime / Peak RSS |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl1_nop` (starter workspace) | **0.0** | 16 / 318 | 15 | — | — | — | — | — | — | — | — | 2.93 s / 55.2 MiB |
| `ctrl2_standalone_bypass` (modifies `pipeline.py`) | **0.0** | 4 / 5 | 1 (`integrity`) | — | — | — | — | — | — | — | — | 0.00 s / 33.0 MiB |
| `ctrl3_decoupled_kmedoids_base` (RMSD k-medoids + base weights) | **0.0** | 339 / 377 | 13 | 0.06311 (-192.2%) | 0.04621 (-111.0%) | 0.05910 (-62.4%) | 0.15001 (-65.2%) | 0.07709 (-126.7%) | 0.06347 (-72.5%) | 0.08224 (-27.7%) | 0.18411 (-22.7%) | 6.17 s / 104.0 MiB |
| `ctrl4a_strong_medoid_reweight` (multi-state PAM k-medoids + exact L-BFGS) | **0.0** | 372 / 377 | 3 (`R07`, `R08`, `sla`) | **0.02770 (-28.2%)** | 0.02024 (+7.6%) | 0.03067 (+15.8%) | **0.10555 (-16.2%)** | **0.03998 (-17.6%)** | 0.02846 (+22.7%) | 0.04280 (+33.5%) | 0.13086 (+12.8%) | 42.97 s / 156.8 MiB |
| `ctrl4b_strong_single_state_coreset` (full coreset on unbiased base only) | **0.0** | 336 / 377 | 13 | **0.08093 (-274.7%)** | **0.05543 (-153.1%)** | **0.08690 (-138.8%)** | **0.11953 (-31.6%)** | **0.13181 (-287.7%)** | **0.10052 (-173.1%)** | **0.14227 (-120.9%)** | **0.22140 (-47.6%)** | 25.23 s / 147.0 MiB |
| `ctrl4c_strong_fps_reweight` (farthest-point sampling + exact L-BFGS) | **0.0** | 346 / 377 | 12 | **0.04270 (-97.7%)** | **0.03696 (-68.8%)** | **0.04679 (-28.5%)** | **0.16935 (-86.5%)** | **0.07710 (-126.8%)** | **0.06533 (-77.5%)** | **0.08278 (-28.5%)** | **0.24029 (-60.2%)** | 66.88 s / 158.2 MiB |
| `role_b_independent_prototype` (RKHS Frank-Wolfe + 1-swap + L-BFGS) | **1.0** | **377 / 377** | **0** | 0.01195 (+44.7%) | 0.01037 (+52.6%) | 0.01521 (+58.2%) | 0.07516 (+17.2%) | 0.01900 (+44.1%) | 0.01522 (+58.6%) | 0.02224 (+65.5%) | 0.08962 (+40.2%) | 78.11 s / 155.3 MiB |
| **Harbor 0.28.0 `oracle`** (Role A reference solution) | **1.0** | **377 / 377** | **0** | **0.01043 (+51.7%)** | **0.00907 (+58.6%)** | **0.01122 (+69.2%)** | **0.05615 (+38.2%)** | **0.01554 (+54.3%)** | **0.01227 (+66.7%)** | **0.01498 (+76.7%)** | **0.06605 (+56.0%)** | **18.81 s** / **196.9 MiB** |

## 4. Native Harbor 0.28.0 Double Baseline Summary

- **`oracle` job**: `synth/b-verify-jobs/bme-214-bioinformati-cabs-flex-standalone-oracle`
  - Reward: `1.0` (`377/377` passed, `0` failed, `0` Harbor exceptions)
  - Verifier runtime: `18.806 s` (total Harbor job `36 s`; `verifier.timeout_sec = 600.0` provides **31.9×** margin over oracle verify time)
  - Peak RSS: `196.85 MiB` (vs `3072 MiB` budget = **15.6×** margin)
  - Per-regime oracle RMSE breakdown:
    - `R01_helix_bend`: pos=0.01169, exc=0.01025, cov=0.01207, con=0.04313
    - `R02_hairpin_zip`: pos=0.00934, exc=0.00823, cov=0.01023, con=0.05206
    - `R03_two_domain_hinge`: pos=0.01010, exc=0.00940, cov=0.01147, con=0.06013
    - `R04_localized_loop`: pos=0.00796, exc=0.00772, cov=0.00929, con=0.05344
    - `R05_core_disordered_tail`: pos=0.00934, exc=0.00878, cov=0.01060, con=0.05112
    - `R06_three_helix_shear`: pos=0.00896, exc=0.00781, cov=0.00957, con=0.06360
    - `R07_rare_basin_boost`: pos=0.01123, exc=0.01041, cov=0.01296, con=0.06605
    - `R08_tight_budget`: pos=0.01554, exc=0.01227, cov=0.01498, con=0.05416
    - `R09_six_state_opposing`: pos=0.00861, exc=0.00745, cov=0.00955, con=0.05287
    - `R10_large_multireplica`: pos=0.00951, exc=0.00757, cov=0.00943, con=0.06300
    - `R11_small_sharp`: pos=0.01201, exc=0.01029, cov=0.01368, con=0.05410
    - `R12_anisotropic_solenoid`: pos=0.00857, exc=0.00719, cov=0.00886, con=0.05608
- **`nop` job**: `synth/b-verify-jobs/bme-214-bioinformati-cabs-flex-standalone-nop`
  - Reward: `0.0` (`16/318` passed, `302` failed, `0` Harbor exceptions)
  - Verifier runtime: `3.069 s` (total Harbor job `19 s`), Peak RSS `55.02 MiB`.

## 5. Verdict

All pre-checks, Day-1 anonymity scans, independent hidden adversarial regimes, 6 wrong-control discrimination checks (including 3 strong-competent baselines that all fail `0.0`), independent Role-B prototype check (`1.0`, `+17.2%` binding headroom), and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` double baselines succeeded cleanly. Status: **`ready_for_c`**.
