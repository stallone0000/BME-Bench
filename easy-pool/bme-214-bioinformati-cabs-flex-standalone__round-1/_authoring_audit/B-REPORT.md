# Role B Independent Verification Report — `bme-214-bioinformati-cabs-flex-standalone` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit

- **Strict Blind Independence**: Designed and implemented the entire hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/regimes.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/` or Role A private reports.
- **Public Handoff Checksums**: Verified exact SHA-256 matches for all 10 files listed in `PUBLIC-HANDOFF.md`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**`; zero leaks of paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Docker Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and retains default `root` user.
- **Real-BME-Systems Authenticity**: Confirmed genuine integration with the upstream coarse-grained protein backbone trajectory/contact-map/clustering codebase (`utils.kabsch`, `ContactMapFactory`, `Trajectory.superimpose_to`, `Clustering.representatives`, `pipeline.fractions`, `pipeline.analyze`, `Trajectory.profiles`).

## 2. Independent Hidden Verifier Design (`tasks/bme-214-bioinformati-cabs-flex-standalone/tests/`)

The verifier runs offline on CPU inside Harbor's main container (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, `trap cleanup EXIT`), stages only the five contract modules (`pipeline.py`, `utils.py`, `cmap.py`, `cluster.py`, `trajectory.py`) into an isolated temporary directory, and evaluates **13 hidden families (83 scored verifier cases covering 512 scored biophysical trajectories + 24 structural/interface/determinism/anti-bypass checks)**:

1. **`integrity_and_staging` (7 cases)**: Exact SHA-256 byte integrity of fixed modules (`pipeline.py`, `utils.py`, `cmap.py`), exact byte prefix integrity of editable modules (`cluster.py`, `trajectory.py`) up to and including `    # EDIT BELOW\n`, silent module import, and anti-monkey-patching checks on all upstream entry points.
2. **`direct_profiles` (6 cases)**: Direct `Trajectory.profiles(probabilities)` verification on `(R, T, N, 3)` ensembles (`4–10` frames, `1–4` probability rows including zero-weight and one-hot rows, stationary residues, rigid translation invariance, rigid rotation invariance, symmetry/PSD of `D`, Cauchy–Schwarz `A^2 <= diag(D)`, input immutability, zero stdout, `<= 1e-7` max abs error vs independent reference).
3. **`interface_and_boundaries` (12 cases)**: Covers full contract domain extremes — min dims (`N=8, R=1, F=6, S=2, k=3`), max dims (`N=80, R=4, T=75, F=300, S=6, k=40`), `k=F-1`, `k=R` (`R=4, T=2, k=4` forced exact replica mass), extreme affinity dynamic range `[1e-6, 1e6]`, all-ones row at `s=0 / mid / S-1`, strong confidence range `[1e-3, 1e2]` with large rigid transforms (`±250 Å`), exact distance == cutoff boundary (`contact == 0.0`), severe replica skew `[0.85, 0.10, 0.04, 0.01]`, `R=1, T=100`, and `S=6` (13 structural states). Checks immutability, zero stdout, valid distinct `ids`, strictly positive `u`, `|sum(u)-1| <= 1e-9`, replica mass conservation `<= 1e-9`, and independent reconstruction `<= 1e-7`.
4. **`determinism_and_antibypass` (4 cases)**: Two repeated-call determinism checks interleaved with unrelated inputs (`<= 1e-12` max abs diff across entire flat output), live upstream call-trace anti-bypass verification (`kabsch`, `superimpose_to`, `mk_dmtx`, `mk_cmtx`, `representatives`, `reduce`, `fractions`, `profiles`), and rigid-motion Kabsch consistency check.
5. **Eight Hidden Scored Biophysical Regimes (`regime_0` .. `regime_7`, 64 trajectories each = 512 trajectories; 48 regime checks)**:
   - `regime_0_single_replica_helix_hinge`: Helix-turn-helix hinge bending (`N=24..36, R=1, T=100, S=4, k=24`), uniform confidence, 7 collective modes.
   - `regime_1_beta_sheet_zipping`: 3-strand antiparallel beta-sheet (`N=28..42, R=3, T=55, S=4, k=24`), core-weighted confidence, cooperative contacts.
   - `regime_2_two_domain_allostery`: Two-domain clamshell (`N=34..48, R=3, T=60, S=5, k=26`), Domain-1 anchored fitting confidence.
   - `regime_3_catalytic_loop_gating`: Barrel core with flexible catalytic gating loop (`N=28..40, R=2, T=80, S=5, k=26`), low loop confidence, high affinity selectivity.
   - `regime_4_coiled_coil_breathing`: 4-replica skewed coiled-coil breathing bundle (`N=30..44, R=4, T=45, S=5, k=27`), mild confidence profile.
   - `regime_5_beta_barrel_skewed_pop`: Beta-barrel multi-basin breathing (`N=24..38, R=3, T=60, S=5, k=26`), heavy Boltzmann population skew.
   - `regime_6_large_chain_multimode`: Large multi-motif chain (`N=50..74, R=2, T=75, S=4, k=26`), 8 collective modes, graded confidence.
   - `regime_7_four_replica_deep_serial`: 4-replica skewed inventory with 6-stage (`B=13` states) deep serial depletion (`N=22..34, R=4, T=50, S=6, k=28`), Domain-1 confidence.
6. **`pooled_and_resources` (6 cases)**: 5 pooled RMS quantitative SLAs across all 512 trajectories + peak process RSS `< 3072 MiB`.

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Harbor Run | Reward | Exceptions | Verifier Counts | Verifier Elapsed | Peak RSS | Timeout Ratio (`600s / verify`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `oracle` | **1.0** | 0 | **83 / 83 pass** (`0` fail) | **38.55 s** | **163.78 MiB** | **15.6×** (`>= 4×`) |
| `nop` | **0.0** | 0 | **8 / 83 pass** (`75` fail) | **8.92 s** | **163.31 MiB** | — |

### Oracle Quantitative Headroom Table (Pooled & Per-Regime)

| Scope | Position (`<=0.0715 / 0.0754`) | Excursion (`<=0.0537 / 0.0554`) | Covariance (`<=0.0871 / 0.0902`) | Contact (`<=0.1684 / 0.1714`) | Activity (`<=0.0134 / 0.0141`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Pooled (512 traj)** | **0.048560** (`+32.08%`) | **0.035306** (`+34.25%`) | **0.055506** (`+36.27%`) | **0.140647** (`+16.48%`) | **0.007885** (`+41.16%`) |
| `regime_0_single_replica_helix_hinge` | 0.0473 (`+37.2%`) | 0.0356 (`+35.8%`) | 0.0566 (`+37.3%`) | 0.1410 (`+17.7%`) | 0.0063 (`+55.3%`) |
| `regime_1_beta_sheet_zipping` | 0.0464 (`+38.5%`) | 0.0348 (`+37.3%`) | 0.0553 (`+38.7%`) | 0.1417 (`+17.4%`) | 0.0062 (`+55.8%`) |
| `regime_2_two_domain_allostery` | 0.0508 (`+32.7%`) | 0.0364 (`+34.3%`) | 0.0563 (`+37.5%`) | 0.1435 (`+16.3%`) | 0.0083 (`+41.1%`) |
| `regime_3_catalytic_loop_gating` | 0.0502 (`+33.4%`) | 0.0352 (`+36.5%`) | 0.0547 (`+39.3%`) | 0.1435 (`+16.3%`) | 0.0077 (`+45.4%`) |
| `regime_4_coiled_coil_breathing` | 0.0490 (`+35.0%`) | 0.0374 (`+32.6%`) | 0.0581 (`+35.5%`) | 0.1430 (`+16.6%`) | 0.0088 (`+37.6%`) |
| `regime_5_beta_barrel_skewed_pop` | 0.0488 (`+35.3%`) | 0.0349 (`+36.9%`) | 0.0560 (`+38.0%`) | 0.1372 (`+19.9%`) | 0.0084 (`+40.5%`) |
| `regime_6_large_chain_multimode` | 0.0446 (`+40.9%`) | 0.0332 (`+40.0%`) | 0.0524 (`+41.9%`) | 0.1396 (`+18.6%`) | 0.0060 (`+57.4%`) |
| `regime_7_four_replica_deep_serial` | 0.0511 (`+32.2%`) | 0.0349 (`+37.0%`) | 0.0545 (`+39.6%`) | 0.1355 (`+20.9%`) | 0.0103 (`+26.7%`) |

- Binding continuous axis (`contact` pooled): **`+16.48%`** headroom (inside the `15%–24%` sweet spot).
- Minimum headroom across all **45 / 45** continuous SLAs (5 pooled + 40 per-regime): **`+16.28%`** (`>= 15%`).

## 4. Independent Wrong-Control Discrimination Matrix (8 Controls, All Failed `0.0`)

All controls were run privately via `authoring/bme-214-bioinformati-cabs-flex-standalone/b-controls/r1_controls.py` against the frozen verifier inside Docker (`--cpus=2`, single-threaded OpenBLAS):

| Control | Description | Reward | Pass / Total | Pooled `pos` (`<=0.0715`) | Pooled `exc` (`<=0.0537`) | Pooled `cov` (`<=0.0871`) | Pooled `con` (`<=0.1684`) | Pooled `act` (`<=0.0134`) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1. `nop` | Untouched starter workspace | **0.0** | 8 / 83 | N/A | N/A | N/A | N/A | N/A |
| 2. `standalone_bypass` | Monkey-patches `pipeline.fractions` + trivial uniform panel | **0.0** | 20 / 83 | N/A | N/A | N/A | N/A | N/A |
| 3. `r0_parallel_reweight` | **Archived Round-0 winning strategy**: static parallel Boltzmann reweighting, no serial depletion or replica mass | **0.0** | 20 / 83 | N/A (replica-mass fail on `R>1`, all 5 SLAs fail on `R=1`) | N/A | N/A | N/A | N/A |
| 4. `r0_parallel_with_repmass` | Round-0 parallel reweighting upgraded with exact replica mass conservation (still lacks 2-pass serial depletion) | **0.0** | 38 / 83 | **0.2796** | **0.1731** | **0.2116** | **0.3250** | **0.3764** |
| 5. `strong_kmedoids_full5qp` | Weighted feature k-medoids per replica + full 5-axis 2-pass replica-constrained simplex QP | **0.0** | 38 / 83 | **0.2968** | **0.1783** | **0.2039** | **0.3244** | **0.1629** |
| 6. `strong_mhl_quadrature` | Coupled 2-pass Frank-Wolfe + replica-constrained FISTA matching `M, H, L` across all `2S+1` stages (omits `A, D`) | **0.0** | 41 / 83 | **0.1765** | **0.1290** | **0.1972** | **0.2435** | **0.0315** |
| 7. `strong_pass1_only` | Coupled 5-axis Frank-Wolfe + replica-constrained FISTA on Pass 1 only (omits Pass-2 depletion & residue) | **0.0** | 38 / 83 | **0.2418** | **0.1387** | **0.1859** | **0.2866** | **0.2827** |
| 8. `strong_linearized_5axis_quadrature` | **Ultra-strong competent baseline**: exact `profiles`, exact replica mass, full 5-axis `M, A, D, H, L` linearized Frank-Wolfe + FISTA across all `2S+1` stages (no nonlinear coupled refinement/exchange) | **0.0** | 41 / 83 | **0.1754** | **0.1004** | **0.1503** | **0.2343** | **0.0360** |

## 5. Verdict

**`ready_for_c`**: Independent blind hidden verifier passes Harbor `oracle = 1.0` (83/83 checks, 38.55 s, 163.8 MiB RSS, `+16.48%` binding pooled headroom, `>= +16.28%` across all 45 continuous SLAs), rejects Harbor `nop = 0.0` (8/83), and rejects all 8 independent wrong controls (`0.0`), including both variants of the archived Round-0 winning strategy and an ultra-strong full 5-axis 2-pass linearized quadrature baseline.
