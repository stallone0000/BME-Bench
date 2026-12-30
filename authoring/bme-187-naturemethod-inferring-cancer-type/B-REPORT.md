# Role B Blind Independent Verifier Report (Round 2)

- **Task ID**: `bme-187-naturemethod-inferring-cancer-type` (`T05_CSB`, stack `compbio-gpu`, CPU-only `gpus = 0`, 2 CPUs, 4096 MiB RAM, `verifier.timeout_sec = 600.0`)
- **Blind Independence**: The complete hidden test suite, mathematical ground-truth engine (`pareto_enum.c`), isolated candidate worker (`worker.py`), grader (`verifier.py`), and `test.sh` were independently designed, built, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) **without ever reading `solution/`**.

---

## 1. Pre-Check & Authenticity Audit

| Check | Result | Evidence |
|---|---|---|
| Public manifest SHA-256 integrity | **PASS** | All 8 public files match `PUBLIC-HANDOFF.md` byte-for-byte (`CONTRACT.md`, `Dockerfile`, `pipeline.py`, `smoke.py`, `v_optimizer.py`, `vertex_labeling_util.py`, `instruction.md`, `task.toml`). |
| Day-1 anonymity & zero provenance leaks | **PASS** | Zero paper title/author/venue/DOI/arXiv/GitHub URLs and zero local usernames/hostnames/internal paths/mirror URLs across `instruction.md`, `task.toml`, and `environment/**`. Hidden `.json.gz` fixtures use anonymous gzip headers (`mtime=0`, empty filename). |
| Authorized base image & root user | **PASS** | `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` and preserves default `root` user. |
| Real-BME-Systems authenticity | **PASS** | Genuine phylogenetic metastatic clonal dissemination inference built directly on upstream `vertex_labeling_util.py` (`MigrationHistoryNode`, `full_adj_matrix_using_inferred_observed_clones`, `migration_number`, `comigration_number_approximation`, `seeding_site_number`, `genetic_distance_score`, `organotropism_score`, `pareto_front`) and `v_optimizer.py` (`filter_batch_pareto`) via fixed `pipeline.py`. |
| Contract unambiguity & fairness | **PASS** | All tree/witness thresholds (`U > 0.05` float64), exact recurrence counts, Pareto eligibility (`|H| <= 12,000`), strictly convex cohort simplex `theta*`, deterministic marker tie-breaks (`alpha, beta, gamma, delta, epsilon`), adaptive 5-readout degradation/depletion model, 6 pooled maxima, and 6 `L_12` regime risks are completely unambiguous. |

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the main container after agent exit and runs `/tests/test.sh` (single-threaded numeric libraries `OPENBLAS/OMP/MKL/TORCH/NUMEXPR_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, `trap cleanup EXIT`, offline).

### 2.1 Verifier Files (572 KiB total)
- `tests/test.sh`: Entrypoint with clean temp directory, `trap cleanup EXIT`, guaranteed `/logs/verifier/results.json` & `/logs/verifier/reward.txt` emission.
- `tests/worker.py`: Isolated candidate subprocess with non-intrusive call-counting wrappers on `vertex_labeling_util.*` and `v_optimizer.infer`, runtime monkeypatch detection, input tensor immutability checks, and raw Python object return via pickle for exact native type checking (rejecting `bool`, `np.generic`, `torch.Tensor` where native Python `int`/`float` is required).
- `tests/verifier.py`: Independent exact mathematical grader across **12 families / 62 checks**, with live `/proc/<pid>/status` `VmHWM` + `ru_maxrss` memory monitoring across worker and children (`<= 3 GiB`), workspace mutation / persistent answer cache detection, compact JSON byte length auditing (`<= 4 MiB`), and fresh-process repeatability testing (`<= 60s`, `<= 1e-7`).
- `tests/pareto_enum.c`: Independent exact branch-and-bound Pareto-optimal history enumerator (cross-checked 100% against brute-force `K^(N-1)` enumeration across 300 random trees).
- `tests/hidden_inputs.json.gz` (215 KiB) & `tests/truth_meta.json.gz` (278 KiB): 30 interleaved scored cohorts of 24 patients (720 patients across 6 biomedical regimes), 2 interface cohorts (`P = 1`, `P = 2`), and 8 adversarial recurrence audit cases (up to `B = 96`, `N = 30`, `K = 7`, `W = 28`).

### 2.2 Hidden Families & Biomedical Regimes (12 Families, 62 Checks)

| Family | Checks | Scope & Adversarial Stress |
|---|---:|---|
| `integrity_and_anti_bypass` | 6 | Exact SHA-256 of `pipeline.py` and fixed prefixes of `vertex_labeling_util.py` (12,345 B) & `v_optimizer.py` (1,048 B); no workspace mutation / answer cache; zero monkeypatching; verified upstream call counts (`infer >= 33`, `temporal >= 731`, scoring ops `>= 723`) and input immutability. |
| `temporal_recurrence_audit` | 8 | Direct `vertex_labeling_util.temporal(A, V)` (CPU tensor, real numeric non-bool dtype, shape `(B,)`, finite, immutability) & `pipeline.recurrences` on: triple chain + witness recurrence; branching multi-match counted once & incomparable sibling zero-recurrence; intervening-site cycles; tiny `N=2, K=2` (`B=1, 2`); polytomy `B=96`; deep reseeding `B=96`; max-scale `N=30, K=7, W=28, B=96`. |
| `interface_and_boundary_cohorts` | 2 | `P=1` (`K=2`, `rec > 0`, exact `U = 0.05` / `0.0500001` threshold, boundary simplex `theta*`); `P=2` (extreme scale pair: tiny `N=2, K=2` zero-count marker tie-break + large `N>=26, K=7` cohort capacity allocation). |
| `scored_functional_and_calibration` | 30 | All 30 scored cohorts (720 patients): native Python types, finite values, root `0`, no duplicate labelings, weights `> 0` summing to `1` (`1e-7`), `1 <= k_p <= 20`, cohort `sum k_p <= 288`, exact Pareto eligibility, driver scores `(m, c, s, g, o)` within `1e-7`, `theta` within `1e-4` of exact simplex optimum, 8 seeding + 4 origin marginals within `1e-5`. |
| `pooled_sla_accuracy` | 6 | 720-patient arithmetic means vs. `[0.218, 0.146, 0.265, 0.178, 0.485, 0.532]` (Origin, Seeder, Route, Carrier, Panel linkage, Forecast). |
| `regime_1_organ_preference` | 1 | 5 cohorts (120p): strongly skewed primary organotropism `O`, `a_1 = 1.18`, `|H|` med 199 (max 864). |
| `regime_2_ancestral_return` | 1 | 5 cohorts (120p): explicit reseeding chains (`rec > 0` in `H` on 113/120 patients, boundary `theta_c = 0`), `a_2 = 1.14`, `|H|` med 180 (max 928). |
| `regime_3_multifurcation` | 1 | 5 cohorts (120p): polytomy hubs (degree 3–6), `a_3 = 1.22`, `|H|` med 196 (max 2,048). |
| `regime_4_parallel_spread` | 1 | 5 cohorts (120p): 3–4 parallel clades independently seeding shared metastatic sites, `a_4 = 1.21`, `|H|` med 204 (max 1,440). |
| `regime_5_scale_and_threshold` | 1 | 5 cohorts (120p): large scale (`N` up to 29, `K` up to 7, `W` up to 28, `|H|` up to 7,680) + exact `U = 0.05`, `0.0499999`, `0.0500001` boundaries, `a_5 = 1.03`. |
| `regime_6_calibration_contrast` | 1 | 5 cohorts (120p): contrasting genetic branch lengths vs. organotropism driving diverse simplex `theta*`, `a_6 = 1.19`, `|H|` med 190 (max 1,368). |
| `determinism_budget_and_serialization` | 4 | Compact JSON over 30 scored calls `<= 4 MiB`, main runtime `<= 480s`, peak RSS `<= 3 GiB`, fresh-process repeatability on scored cohort 0 within `60s` and `1e-7`. |

---

## 3. Wrong-Control Discrimination Matrix (`b-controls-r2/`)

All 7 independent wrong controls were executed in isolated Docker containers (`--rm --cpus=2`, single-threaded numeric libs) against the frozen `/tests/test.sh`:

| Control | Description | Pass / Total | Reward | Failure Mechanism |
|---|---|---:|---:|---|
| `ctrl1_nop` | Untouched starter stubs | 4 / 16 | **0.0** | Worker raises `NotImplementedError`; caught cleanly without crashing grader. |
| `ctrl2_standalone_bypass` | Modifies `pipeline.py` and returns trivial `[0]*N` panels | 17 / 62 | **0.0** | Fails `integrity_and_anti_bypass` (`pipeline_py_unchanged`) + 0/2 interface + 0/30 scored cohorts. |
| `ctrl3_decoupled_no_temporal` | `temporal()` returns zeros; top-12 `Q` ignoring 8+4 marginals | 12 / 62 | **0.0** | Fails 6/8 `temporal_recurrence_audit` + 0/2 interface + 0/30 scored cohorts (driver `c` & marginal errors). |
| `ctrl4_strong_competent_baseline` | Bug-free exact `temporal`, `H`, `theta*`, 8+4 marginals via LP BFS + top-`Q` cells (fixed-12, mode rep, KL weights) | 51 / 62 | **0.0** | Passes 46/46 functional/calibration/marginal checks; **fails 5/6 pooled axes** (`O=1.134, S=1.050, R=1.715, C=1.348, F=1.057`) and **all 6/6 regimes** (`1.240–1.485`). |
| `ctrl5_strong_competent_centroid` | Same as `ctrl4` + exact intra-cell centroid representatives | 51 / 62 | **0.0** | Passes 46/46 functional checks; **fails 5/6 pooled axes** (`O=1.092, S=1.026, R=1.517, C=1.263, F=1.057`) and **all 6/6 regimes** (`1.112–1.368`). |
| `ctrl6_r1_winner` | Archived Round 1 winning strategy (`a-controls/r1_winner/`) | 19 / 62 | **0.0** | Passes integrity (6/6), recurrence (8/8), repeatability (4/4); fails `interface_cohort_1_P2` & all 30/30 scored cohorts on Round 2 coupled origin-signature marginals (`1e-2–1.4e-1 > 1e-5`). |
| `ctrl7_strong_cohort_alloc_kl` | Bug-free exact `temporal`/`H`/`theta*`/8+4 marginals + centroid reps + KL weights + **greedy cohort-level 288 budget allocation** | 51 / 62 | **0.0** | Passes 46/46 functional checks; **fails 5/6 pooled axes** (`O=1.089, S=1.020, R=1.517, C=1.258, F=1.033`) and **all 6/6 regimes** (`1.110–1.360`). |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker -p tasks/bme-187-naturemethod-inferring-cancer-type -a {oracle,nop}`:

| Run | Reward | Exceptions | Passed Cases | Verifier Time | Main / Repeat Sec | Peak RSS | Compact JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **0** | **62 / 62** | **27.05 s** (`22.2x` under 600 s timeout) | 21.27 s / 2.94 s | 612.56 MiB (`<= 3072 MiB`) | 963,336 B (`0.919 MiB <= 4 MiB`) |
| **Harbor `nop`** | **0.0** | **0** | 4 / 16 | 2.87 s | 2.13 s / — | 528.35 MiB | — |

Oracle numerical precision on functional audits:
- `max_theta_err = 5.28e-7` (`<= 1e-4`)
- `max_marginal_err = 4.34e-7` (`<= 1e-5`)
- `max_score_err = 2.66e-15` (`<= 1e-7`)

### 4.1 Oracle vs. Strong Competent Controls vs. Contract Ceilings (Headroom Table)

| Axis / Regime | Ceiling | Oracle Value | Oracle Ratio | Oracle Headroom | `ctrl4` (fix12 mode) | `ctrl5` (fix12 cent) | `ctrl7` (cohort-alloc KL) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled Origin | `0.218` | `0.1442` | `0.6617` | **33.8%** | `1.1338` (FAIL) | `1.0919` (FAIL) | `1.0886` (FAIL) |
| Pooled Seeder | `0.146` | `0.0904` | `0.6191` | **38.1%** | `1.0504` (FAIL) | `1.0257` (FAIL) | `1.0203` (FAIL) |
| Pooled Route | `0.265` | `0.2220` | `0.8378` | **16.2%** | `1.7145` (FAIL) | `1.5167` (FAIL) | `1.5171` (FAIL) |
| Pooled Carrier | `0.178` | `0.1293` | `0.7264` | **27.4%** | `1.3476` (FAIL) | `1.2625` (FAIL) | `1.2576` (FAIL) |
| Pooled Panel linkage | `0.485` | `0.3400` | `0.7011` | **29.9%** | `0.7711` (pass) | `0.7711` (pass) | `0.7483` (pass) |
| Pooled Forecast | `0.532` | `0.3811` | `0.7163` | **28.4%** | `1.0567` (FAIL) | `1.0567` (FAIL) | `1.0326` (FAIL) |
| Regime 1 (`a_1=1.18`) | `1.000` | `0.6782` | `0.6782` | **32.2%** | `1.2904` (FAIL) | `1.1894` (FAIL) | `1.1847` (FAIL) |
| Regime 2 (`a_2=1.14`) | `1.000` | `0.7709` | `0.7709` | **22.9%** | `1.3755` (FAIL) | `1.3006` (FAIL) | `1.2943` (FAIL) |
| Regime 3 (`a_3=1.22`) | `1.000` | `0.7138` | `0.7138` | **28.6%** | `1.4457` (FAIL) | `1.2314` (FAIL) | `1.2347` (FAIL) |
| Regime 4 (`a_4=1.21`) | `1.000` | `0.6774` | `0.6774` | **32.3%** | `1.2510` (FAIL) | `1.1116` (FAIL) | `1.1099` (FAIL) |
| Regime 5 (`a_5=1.03`) | `1.000` | `0.7798` | `0.7798` | **22.0%** | `1.4849` (FAIL) | `1.3676` (FAIL) | `1.3604` (FAIL) |
| Regime 6 (`a_6=1.19`) | `1.000` | `0.6875` | `0.6875` | **31.3%** | `1.2398` (FAIL) | `1.1395` (FAIL) | `1.1383` (FAIL) |

Binding continuous oracle headroom is **16.2%** on Pooled Route and **22.0% / 22.9%** on Regimes 5 & 2 (squarely inside the `15%–24%` sweet spot), while all 7 wrong controls (including strong competent baselines with exact marginals, centroid reps, KL weights, and cohort allocation, plus the archived Round 1 winner) decisively fail with `reward = 0.0`.

Status: **`ready_for_c`**.
