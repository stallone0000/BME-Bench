# Role B Independent Blind Grader Report — `bme-187-naturemethod-inferring-cancer-type`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity

- **Blindness maintained**: `tasks/bme-187-naturemethod-inferring-cancer-type/tests/` was designed, implemented, brute-force verified, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/` or `A-REPORT.md`.
- **Day-1 anonymity & provenance**: Verified zero leaks of paper titles, authors, venues, DOIs, arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames, hostnames, internal paths, or domestic mirrors across `instruction.md`, `task.toml`, `environment/**`, and the newly authored `tests/**`.
- **Container & contract compliance**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` with default `root` user and CPU thread caps (`OPENBLAS_NUM_THREADS=2`, etc.); `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems authenticity**: Genuine computational cancer phylogenetics and metastatic migration-history inference built directly on the vendored upstream CPU tensor driver (`pipeline.py`), witness tree expansion & scoring (`vertex_labeling_util.py`), and batch Pareto filtering (`v_optimizer.py`). No ambiguity or contradictions were found in `CONTRACT.md`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-187-naturemethod-inferring-cancer-type/tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh` (no separate `tests/Dockerfile`, no custom seccomp/Landlock interference, offline only, temporary directory cleaned via `trap cleanup EXIT`).

| File | Role |
|---|---|
| `tests/exact_engine.cpp` | Independent C++ exact Pareto-optimal enumerator (`enumerate_pareto`) using exact Sankoff migration lower bounds (`m <= m_single`), sound `(m_lb, c_lb, s_lb)` strict-dominance pruning, and exact ancestral same-route recurrence bitmasks (`eval_batch_exact`). Cross-checked 40/40 (100%) against pure-Python brute force on random trees (`N <= 7, K <= 4`). |
| `tests/workloads.py` | Deterministic generator for the 12 scored cohorts × 24 patients (288 patients, `N in [16..30]`, `K in [2..7]`, `W in [7..22]`, `median|H| = 540`, `max|H| = 4860`), 2 boundary cohorts (`P=1, N=2, K=2, W=2` and `P=2, N=30, K=7, W=28` with exact `U == 0.05`, `0.05 - 1e-12`, and `0.05 + 1e-12`), and 8 adversarial `temporal(A, V)` recurrence audit suites up to `B = 96`. |
| `tests/candidate_runner.py` | Fresh isolated candidate execution harness (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=1`, 480s timeout), verifying upstream module bindings (`pipeline.v_optimizer`, `pipeline.vu`), input tensor non-mutation, native Python return types, compact JSON byte length (`<= 4 MiB`), peak RSS (`<= 3 GiB`), and wall-clock runtime. |
| `tests/grader.py` | Independent grader checking exact SHA-256 hashes of immutable starter prefixes (`pipeline.py`: 1,714 B; `v_optimizer.py` prefix: 1,048 B; `vertex_labeling_util.py` prefix: 12,345 B), compiling `exact_engine.cpp` freshly, validating all 32 checks across 8 hidden families, running a second fresh-process determinism audit, and emitting `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |
| `tests/test.sh` | Executable Harbor entrypoint handling crashes/timeouts cleanly and guaranteeing `results.json` + `reward.txt` (`1.0` iff 100% of checks pass, else `0.0`). |

---

## 3. Eight Independent Hidden Verification Families (32 Checks)

| Family | Checks | Scope & Adversarial Stress |
|---|---:|---|
| `F1_organotropism_dissemination` | 2 | Cohorts 0–1 (48 patients): rare-ancestor / common-descendant organotropism vs. cascade trade-offs (`K=5..7, N=16..22`), cohort `theta` (`<= 1e-4`), eligibility, driver 5-score agreement (`<= 1e-7`), cohort risk `<= 1.0`. |
| `F2_ancestral_recurrence_cycles` | 2 | Cohorts 2–3 (48 patients): deep reseeding backbones where 48/48 patients have nonzero ancestral recurrence (`temporal > 0`) on the Pareto front. |
| `F3_polytomy_multimodal_cascades` | 2 | Cohorts 4–5 (48 patients): high-degree multifurcations (`K=6..7, N=17..23`, `median|H| ~ 950`) inducing broad multimodal seeding ambiguity where MAP/clustering compression fails. |
| `F4_polyclonal_parallel_waves` | 2 | Cohorts 6–7 (48 patients): 2–3 parallel subtrees sharing metastatic site subsets (`K=6..7, N=17..23`), distinguishing incomparable parallel comigration from nested ancestral recurrence. |
| `F5_scale_boundary_cutoff_stress` | 2 | Cohorts 8–9 (48 patients): `N` up to 30, `K=2..7`, exact `U == 0.05` / `0.05 - 1e-9` / `0.05 + 1e-9` witness cutoff stress, extreme SNV dynamic range (`1..3000`), and steep organotropism `O`. |
| `F6_simplex_calibration_extremes` | 2 | Cohorts 10–11 (48 patients): contrasting calibration regimes across the 2-simplex (`K=6..7, N=16..22`). |
| `F7_direct_temporal_recurrence_audits` | 8 | Direct `vertex_labeling_util.temporal(A, V)` & `pipeline.recurrences` audits: multi-return chains, multi-match branching (count earlier edge once), incomparable parallel zero-recurrence, witness-triggered recurrence, arbitrary intervening sites, multifurcation `B=96`, single-item `B=1`, and max-scale `N=30, K=7, W=28, B=96`. |
| `F8_integrity_interface_pooled_and_budget` | 12 | Immutable SHA-256 prefixes, clean execution, upstream module binding, tensor non-mutation, native Python types, boundary cohorts (`P=1, N=2, K=2` and `P=2, N=30, K=7, W=28`), fresh-process determinism, compact JSON `<= 4 MiB`, RAM `<= 3 GiB`, runtime `<= 480s`, and the 4 pooled SLAs + max cohort risk. |

---

## 4. Mandatory Discrimination Control Matrix (Frozen `tests/test.sh`)

All 5 private controls live in `authoring/bme-187-naturemethod-inferring-cancer-type/b-controls/` (never inside `tasks/`) and were executed in isolated `--cpus=2` Docker containers against the exact frozen `/tests/test.sh`:

| Control | Description | `smoke.py` | Cases Passed | Failed Families | Pooled `[O, S, R, C]` | Max Cohort Risk | Reward |
|---|---|---|---:|---|---|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | Fail | 1 / 10 | F1–F8 | N/A (crashed) | N/A | **0.0** |
| `ctrl2_standalone_bypass` | Edits `pipeline.py` to bypass upstream scoring path | N/A | 7 / 32 | F1–F7, F8 (SHA-256, pooled) | N/A (ineligible) | N/A | **0.0** |
| `ctrl3_decoupled_naive` | Returns eligible all-primary labeling, `temporal = 0`, static `theta = [1/3,1/3,1/3]` | Pass | 10 / 32 | F1–F7, F8 (boundary `theta`, pooled) | N/A (score/theta fail) | N/A | **0.0** |
| `ctrl4_strong_top6_map` | **Strong competent baseline**: exact `temporal` (8/8), exact Pareto `H_p`, exact `theta*` (`< 1e-4`), exact `Q_p`, Top-6 MAP renormalized | Pass | 19 / 32 | **F1–F6 (0/12 cohorts)**, F8 (pooled SLA) | `[0.3591, 0.2242, 0.5243, 0.3035]` | **6.796** (`> 1.0`) | **0.0** |
| `ctrl5_strong_kmedoids` | **Strong competent baseline**: exact `temporal` (8/8), exact `H_p`, exact `theta*`, exact `Q_p`, weighted 6-medoid Voronoi quantization on joint 4-metric space | Pass | 19 / 32 | **F1–F6 (0/12 cohorts)**, F8 (pooled SLA) | `[0.2148, 0.1659, 0.1062, 0.2028]` | **4.041** (`> 1.0`) | **0.0** |

Additionally, offline calibration verified that even an exact-`H_p`/exact-`theta*`/exact-`Q_p` marginal compressor optimizing **Origin-only** fails the Seeding clone pooled SLA (`0.04585 > 0.043`), while `no_temporal` fails cohort `theta` (`max_err = 0.0658 >> 0.0001`), `static_theta` fails (`MaxRisk = 12.99`), and `min_m_only` fails (`MaxRisk = 8.38`).

---

## 5. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` with zero exceptions:

- **Harbor `oracle`**: `reward.txt = 1.0` (`32/32` passed across all 8 families, `0` exceptions).
  - Exact verifier duration: **6.99 s** (candidate wall time: **4.05 s**, `elapsed_sec = 2.70 s`; total Harbor job time: **22.5 s**).
  - Timeout ratio: `verifier.timeout_sec (600s) / 6.99s = 85.8×` (and `26.7×` total job time; well above `>= 4×`).
  - Peak RSS: **573.25 MiB** (`<= 3072 MiB` budget, `81.3%` headroom).
  - Compact JSON size: **206,162 bytes** (`<= 4,194,304 bytes`, `95.1%` headroom).
  - Fresh-process determinism: `theta_diff = 0.0`, `max_marginal_diff = 0.0`.
  - Calibration agreement across all 12 cohorts: `max |theta - theta*| = 0.000000 <= 0.0001`.
- **Harbor `nop`**: `reward.txt = 0.0` (`1/10` passed, `0` exceptions, total Harbor job time **18 s**).

### Quantitative SLA & Headroom Table (Harbor Oracle vs. Strong Baselines)

| Metric | `CONTRACT.md` Limit | Harbor `oracle` | Oracle Headroom | `ctrl4_strong_top6_map` | `ctrl5_strong_kmedoids` |
|---|---:|---:|---:|---:|---:|
| Pooled Origin Error | `<= 0.0660` | **0.041581** | **+37.00%** | 0.359058 (-444.0%) | 0.214794 (-225.5%) |
| Pooled Seeding Clone Error | `<= 0.0430` | **0.027080** | **+37.02%** | 0.224213 (-421.4%) | 0.165861 (-285.7%) |
| Pooled Route Error | `<= 0.0570` | **0.023206** | **+59.29%** | 0.524319 (-819.9%) | 0.106175 (-86.3%) |
| Pooled Clone-to-Dest Error | `<= 0.0435` | **0.024905** | **+42.75%** | 0.303527 (-597.8%) | 0.202757 (-366.1%) |
| Max Cohort Risk ($L_8$) | `<= 1.0000` | **0.575936** | **+42.41%** | 6.795516 (-579.6%) | 4.041100 (-304.1%) |
| Max Cohort $\|\hat\theta - \theta^*\|_\infty$ | `<= 0.0001` | **0.000000** | **100.00%** | 0.000000 (pass) | 0.000000 (pass) |
| Direct `temporal(A, V)` Audits | `8 / 8` | **8 / 8** | Exact | 8 / 8 | 8 / 8 |
| **Overall Reward** | **1.0** | **1.0** | **PASS** | **0.0 (FAIL)** | **0.0 (FAIL)** |

Temporary Docker tag `bmebench-b-bme-187-naturemethod-inferring-cancer-type:verify` has been removed and zero orphaned containers remain. Task is **ready for Role C**.
