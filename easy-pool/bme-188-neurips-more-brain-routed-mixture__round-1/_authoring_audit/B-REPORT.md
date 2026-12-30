# Role B Blind Independent Verifier Report — `bme-188-neurips-more-brain-routed-mixture` (Round 1)

## 1. Pre-Check & Authenticity Audit

- **Strict Blind Independence**: Designed, calibrated, implemented, and froze the complete hidden verifier (`tasks/bme-188-neurips-more-brain-routed-mixture/tests/`) strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`, without reading `tasks/.../solution/` at any point.
- **Day-1 Anonymity & Hash Integrity**: Verified exact SHA-256 matches for all 9 public files against `PUBLIC-HANDOFF.md`. Full text scans across `instruction.md`, `task.toml`, `environment/`, and `tests/` returned zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. No `__pycache__`, binaries, archives, or symlinks remain under `tasks/`.
- **Dockerfile & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/PyTorch env vars, and stores frozen reference copies in `/opt/frozen/`.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream integration into `BrainMoEMulti` (`brain_moe_encoder.py`), `ExpertRouter` / `DiffuseRouter` (`routers.py`), `RidgeRegression` / `BrainNetwork` (`base_encoders.py`), and `prf.py` (`create_prf_matrix`), solving a coupled nonlinear fMRI inverse problem (retinotopic pRF encoding, divisive contrast adaptation across rapid event sequences, simultaneous multi-slice paired-plane leakage with latent binary navigator segments, AR(1) temporal + low-rank physiological spatial noise, unmarked slab faults, censoring, nuisance regression, discrete eye-tracker epoch registration, and frozen hierarchical MoE decoder conditioning).
- **Contract Consistency**: `CONTRACT.md` is unambiguous across all interfaces, forward equations, array layouts, hard checks, tolerances, timeouts, memory limits, and paired pooled/regime accuracy SLAs.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

| File | Role |
|---|---|
| `tests/test.sh` | Executable Harbor entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread env caps, crash-safe fallback writing `results.json` & `reward.txt`). |
| `tests/phantoms_hidden.py` | Independent deterministic forward model & phantom generator strictly from `CONTRACT.md` (smoke fixture, fresh component subject with arbitrary `W_arb` in `[-1.2, 1.2]`, and 12 adversarial biophysical regimes × 3 subjects = 36 scored subjects). |
| `tests/worker_hidden.py` | Persistent isolated worker subprocess over private binary pipe fds (immune to candidate `stdout`/`stderr`), enforcing read-only input arrays (`writeable=False`), capturing native `np.ndarray` type & C-contiguity metadata prior to IPC serialization, and reporting `VmHWM` peak RSS. |
| `tests/verify_bme188.py` | Orchestrates all 18 verification families (`63` total checks), loads the clean frozen probe directly from `/opt/frozen/`, enforces per-phase timeouts (`30s` startup, `20s` probe, `25s` smoke, `60s` component, `45s` per subject, `600s` total) and total memory ceiling (`<= 3072 MiB` verifier + worker peak RSS). |

### Hidden Verification Families (18 Families, 63 Checks)

1. `ast_and_file_integrity` (1): Exact AST comparison of `/workspace/{base_encoders.py, prf.py, brain_moe_encoder.py, routers.py}` against `/opt/frozen/`, permitting edits exclusively inside `BrainMoEMulti.calibrate`, `BrainMoEMulti.recover`, and `ExpertRouter.subject_maps`.
2. `worker_and_probe_integrity` (3): Worker startup, initial and post-evaluation frozen probe integrity (`eval()` mode, exact SHA-256 match of every parameter & buffer tensor, verified `/workspace/*.py` module paths).
3. `smoke_interface_contract` (1): Shape-only smoke fixture (`V=6, J=R=B=K=F=P=L=1, G=2, E=N=4, T=11`) verifying native `np.ndarray`, exact shapes/dtypes, C-contiguity, and finiteness.
4. `component_anti_bypass_symmetry` (1): Fresh full-scale subject with arbitrary `W_arb` in `[-1.2, 1.2]`, verifying `calibrate`, exact `subject_maps` (`<= 1e-9`), and `recover(scan, M+)` vs `recover(scan, -M+)` sign-symmetry (`O+ == O-`, `||X+|| > 1e-3`, `||X- + X+|| / ||X+|| <= 0.05`, `||X- - X+|| / ||X+|| >= 1.5`).
5–16. **12 Adversarial Biophysical Regimes** (3 subjects each = 36 per-subject hard checks + 12 regime SLA checks = 48 checks):
   - `R01_nominal_balanced`: Balanced multi-run rapid event-related visual fMRI baseline.
   - `R02_strong_adaptation`: Elevated adaptation strength (`1.85–2.55`) and longer retention (`tau=4.8 s`).
   - `R03_severe_slice_leakage`: 5 navigator segments per run with wide paired-plane leakage contrast (`0.04` vs `0.43`).
   - `R04_heavy_slice_faults`: Elevated unmarked slab-fault rate (`7.8% < 10%`) with `1.4–2.0 pp` slab errors.
   - `R05_high_ar1_temporal`: Strong temporal autocorrelation (`rho = 0.66`) across irregular censoring gaps.
   - `R06_strong_spatial_modes`: Strong shared physiological spatial modes (`L=8`, `mode_std = 0.85`).
   - `R07_rapid_overlap_hrf`: Dense rapid ISI (`1.55–2.05 s`) with heterogeneous 3-class vascular HRFs.
   - `R08_heavy_censoring_trunc`: Heavy burst motion censoring (`16%`, 2–4 volume bursts) + shortened end tail (`7.5 s`).
   - `R09_large_gaze_peripheral`: Wide gaze shifts (`span = 1.65 deg`) across peripheral receptive fields.
   - `R10_anisotropic_prior`: Strongly anisotropic and cross-channel correlated visual field prior (`r_ch = 0.58`, `aniso = 1.45`).
   - `R11_strong_nuisance_drift`: Large-amplitude temporal nuisance drift/respiration/motion (`nuis_std = 3.5`).
   - `R12_joint_multimechanism`: Simultaneous multi-mechanism stress combining strong adaptation, high leakage, elevated faults, high `rho`, strong spatial modes, censoring, and slow vascular HRFs.
17. `pooled_accuracy_sla` (6): Unweighted mean across all 12 regimes for `W`, `X`, `Spatial differences of X`, `Adaptation S`, `Clean test BOLD`, and `C`.
18. `determinism_and_statelessness` (1): Re-running subject 0 in the same worker after all other 35 subjects reproduces `(W, M, O, X, C)` within `1e-12` max abs diff.
19. `resource_and_memory_budget` (2): Sum of verifier + worker peak RSS `<= 3072 MiB` and total runtime `<= 600 s`.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Harbor Reward | Exceptions | Checks Passed | Verifier Time | Peak RSS (Ver + Wrk) |
|---|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **`1.0`** | `0` | **`63 / 63`** | `84.362 s` (`7.11×` below `600 s` timeout) | `1281.72 MiB` (`643.71 + 638.01 <= 3072`) |
| **Harbor `nop`** | **`0.0`** | `0` | **`6 / 63`** (`57` fail, `16` failed families) | `4.579 s` | `1112.85 MiB` (`599.90 + 512.95 <= 3072`) |

### Oracle Quantitative Accuracy & Fair Headroom Table

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `W` | `0.031064` | `0.0390` | **+20.35%** | `0.036096` (`R02`) | `0.0467` | **+22.71%** |
| `X` | `0.166170` | `0.2240` | **+25.82%** | `0.173043` (`R10`) | `0.2590` | **+33.19%** |
| `Spatial diff of X` | `0.312227` | `0.3900` | **+19.94%** | `0.324742` (`R10`) | `0.4350` | **+25.35%** |
| `Adaptation S` | `0.054562` | `0.0770` | **+29.14%** | `0.057562` (`R08`) | `0.0870` | **+33.84%** |
| `Clean test BOLD` | `0.056889` | `0.0745` | **+23.64%** | `0.062929` (`R05`) | `0.0915` | **+31.22%** |
| `C` | `0.113749` | `0.1590` | **+28.46%** | `0.119907` (`R09`) | `0.1850` | **+35.19%** |

All 36/36 discrete eye-tracker offsets `O` matched truth exactly, repeat max abs diff was `<= 1e-12`, and all binding axes sit cleanly above the `>= 15%` fair headroom requirement (`19.9%–29.1%` pooled).

---

## 4. Discrimination Control Matrix (8 Independent Wrong Controls)

All wrong controls were kept privately under `authoring/bme-188-neurips-more-brain-routed-mixture/b-controls/` and executed against the frozen hidden verifier (`tests/test.sh`):

| Control | Description | Reward | Pass / 63 | Failed Fams | Pooled `W` | Pooled `X` | Pooled `diff` | Pooled `S` | Pooled `D` | Pooled `C` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Oracle (Harbor)** | Full coupled solution | **1.0** | **63/63** | **0** | **0.0311** | **0.1662** | **0.3122** | **0.0546** | **0.0569** | **0.1137** |
| `ctrl1_nop` (Harbor) | Untouched starter workspace | **0.0** | 6/63 | 16 | — | — | — | — | — | — |
| `r1_ctrl2_standalone_bypass` | Ignores passed `maps` sign in `recover` (fails `component_anti_bypass_symmetry`: `sum_ratio=2.0`, `diff_ratio=0.0`) | **0.0** | 8/63 | 14 | 0.4859 | 1.0118 | 1.0263 | 0.9852 | 1.0094 | 0.9926 |
| `r1_ctrl3_decoupled_naive` | OLS/ridge ignoring adaptation, leakage, AR(1), modes, faults, and correlated prior | **0.0** | 21/63 | 13 | 0.4860 | 1.8822 | 4.5065 | 0.5044 | 0.4836 | 2.3453 |
| `r1_ctrl4_r0_winner_linear` | **Archived Round-0 winning strategy** (exact linear GLS + AR(1) + spatial modes + slab faults + `cov^{-1}` + `O` registration, no adaptation/leakage) | **0.0** | 36/63 | 13 | 0.4807 | 0.4651 | 0.7024 | 0.5052 | 0.4197 | 0.4266 |
| `r1_ctrl5a_strong_static_adpt` | **Strong competent ablation A**: exact everything except static average adaptation (`S_bar=0.45`) | **0.0** | 42/63 | 13 | 0.1778 | 0.2804 | 0.4608 | 0.1786 | 0.2176 | 0.2399 |
| `r1_ctrl5b_strong_avg_leak` | **Strong competent ablation B**: exact everything except midpoint leakage `0.5*(leak[:,0]+leak[:,1])` (no binary segment inference) | **0.0** | 44/63 | 13 | 0.0955 | 0.3009 | 0.4754 | 0.1343 | 0.1616 | 0.2980 |
| `r1_ctrl5c_strong_no_faults` | **Strong competent ablation C**: exact everything except omitting slab-fault detection/imputation | **0.0** | 44/63 | 13 | 0.0716 | 0.3308 | 0.5649 | 0.1274 | 0.1316 | 0.2018 |
| `r1_ctrl5d_strong_no_modes` | **Strong competent ablation D**: exact everything except diagonal spatial weighting ignoring physiological `modes` | **0.0** | 34/63 | 13 | 0.1069 | 0.4576 | 0.7688 | 0.1801 | 0.1964 | 0.3045 |

Every single wrong control — including the Round-0 winning linear GLS strategy and all four strong-competent single-mechanism ablations — scores `0.0` and fails all 6 quantitative accuracy axes across all 12 regimes plus the pooled SLA (13+ failed families).

---

## 5. Hygiene & Readiness Verdict

- Temporary verification Docker image `bmebench-b-bme-188-neurips-more-brain-routed-mixture:verify` removed; zero running/orphaned containers remain.
- Verdict: **`ready_for_c`**.
