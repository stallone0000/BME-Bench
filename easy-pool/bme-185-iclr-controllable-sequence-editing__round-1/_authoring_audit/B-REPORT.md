# Role B Blind Independent Verifier Report — `bme-185-iclr-controllable-sequence-editing` (Round 1)

## 1. Pre-Check & Authenticity Audit
- **Blind Independence**: `tests/hidden_cohorts.py`, `tests/verify_submission.py`, and `tests/test.sh` were designed, implemented, self-audited, and validated against 5 independent wrong controls strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before inspecting `solution/` or running the native Harbor `oracle` baseline.
- **Day-1 Anonymity & Zero Provenance Leaks**:
  - All 7 agent-visible file SHA-256 digests match `PUBLIC-HANDOFF.md` verbatim.
  - Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, shared paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, `panel.npz` zip entries/metadata, or `tests/**`.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread env vars (`OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2`), and runs offline with `cpus = 2`, `gpus = 0`, `memory_mb = 4096`.
- **Real-BME-Systems Authenticity**:
  - Genuine neural-physics inverse reconstruction and counterfactual trajectory editing through the frozen upstream `LabModel` (`TransformerEncoder` + `DateTimeEmbedding` + concept-based lab decoder `inference_edit` + frozen `panel.npz` weights), coupled with two-port chamber carryover (`retain`), downstream port cross-talk (`exchange`), multi-visit specimen pooling (`mix`), causal 3-release irrevocable commitment, and discrete balanced calibration bridge inference with overlapping shared bank reference patterns and cross-release links.
- **Contract Consistency**: `CONTRACT.md` is unambiguous, self-consistent, and mathematically complete.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-185-iclr-controllable-sequence-editing/tests/`)
- **`tests/hidden_cohorts.py`**:
  - Isolated pristine `RefLabModel` loaded directly from SHA-256-verified `/workspace/panel.npz` so independent replay `Y(v)` and `Y(keep * v)` executes zero candidate-modifiable code.
  - Exact Contract fluid operator `ref_fluid_forward`, release slicer `slice_release_batch`, and self-auditing generator (`audit_scored_cohort`) asserting 100% of `CONTRACT.md` invariants on every generated cohort.
  - 4 small single-release probes (`N in {2,4,6,8}`, `T in {2,3,4}`, `M in {4,10,12,15,20}`, `K in {4,12,24,36,48}`) + 10 scored hidden cohorts (`N = 144`, `T = 12`, `M = 60`, `K = 144`, 3 causal releases) spanning **7 distinct verification families** and **8+ distinct adversarial biomedical/physical regimes** (6 Standard + 4 High Carryover; 2 Low-Keep `< 0.45` + 8 Normal-Keep).
- **`tests/verify_submission.py`**:
  - Verifies exact SHA-256 of `/workspace/panel.npz`, exact prefix/suffix byte SHA-256 outside `# BEGIN EXTENSION` / `# END EXTENSION` in `/workspace/model.py`, single marker occurrence, and Python AST check ensuring no frozen `LabModel` methods (`__init__`, `extract_pad_mask`, `extract_date_by_index`, `calc_time_delta`, `encode_inputs`, `inference_edit`) are shadowed.
  - Instantiates ONE `LabModel` via `model.load_model()`, verifies frozen CPU float64 eval state with `requires_grad=False`, and attaches a forward hook on `net.concept_act` verifying `>= N * T` rows observed during EVERY `simulate` call (and hook anti-tampering).
  - Verifies byte-exact input immutability (`batch` and `edits`), determinism (`<= 1e-10` across repeated 2-visit release separated by a distinct intervening study), explicit edit sensitivity on `simulate`, exact replay agreement (`<= 1e-7`), causal 3-release irrevocable commitment, all 50 cohort inequalities + 5 pooled RMS inequalities, early-stop on hard failure or `> 5x` ceiling blowup, and peak worker RSS `<= 3072 MiB`.
- **`tests/test.sh`**: Runs cleanly from a temporary directory (`trap cleanup EXIT`), catches crashes/timeouts safely, and always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.

### Hidden Families & Regimes (17 Cases across 7 Families)

| Family | Cases | Regime / Adversarial Stress Covered |
|---|---|---|
| `integrity_and_probes` | 5 | Byte-exact `panel.npz` & `model.py` prefix/suffix + AST anti-shadowing; determinism & cross-study isolation (`<= 1e-10`); minimal missingness probe `(2,2,4,4)` with all-NaN row 0; irregular dims `(6,3,15,36)`; full single-release replay & explicit edit sensitivity `(8,4,20,48)` |
| `cohort_nominal_and_temporal` | 2 | `cohort_00` Standard nominal ward (`retain 0.08–0.25`, `ex 0.07–0.19`); `cohort_01` Extreme 1–48h bimodal clock gaps + leap-year (`2024-02-28`) & year-end (`2025-12-31`) rollovers |
| `cohort_missingness_and_heteroscedastic` | 2 | `cohort_02` Heavy 42% missingness + 18% all-NaN early rows + wide `[0.61, 1.62]` history; `cohort_03` Bimodal heteroscedastic `[0.004, 0.010]` analytical noise + asymmetric `(6,4)/(4,6)` weak-bridge bank splits |
| `cohort_deep_pool_and_low_keep` | 2 | `cohort_04` Deep 2–4 visit lag pooling + negative channel-1 correlation (`85%`) + high persistence + strong nonlinear `slope`; `cohort_05` Standard aggressive block-withholding (`mean(keep)=0.369 < 0.45`, triggering `0.00932` contrast limit) |
| `cohort_high_retention_and_exchange` | 2 | `cohort_06` High Carryover severe chamber retention (`retain` up to `0.42`); `cohort_07` High Carryover severe port cross-talk (`exchange` up to `0.315`) with strongly contrasting paired histories |
| `cohort_coupled_high_carryover` | 2 | `cohort_08` Coupled high `retain`/`exchange` + strong nonlinear `slope` + deep lag + asymmetric `(6,4)/(4,6)` banks + 48h gaps; `cohort_09` High Carryover + low keep (`mean(keep)=0.370 < 0.45`) + heteroscedastic noise up to `0.0095` |
| `pooled_and_resources` | 2 | Pooled RMS across all 10 cohorts against all 5 pooled `CONTRACT.md` ceilings; peak worker RSS `<= 3072 MiB` + final frozen model state check |

## 3. Discrimination Matrix — 7 Independent Wrong Controls (All Score `0.0`)

All controls were executed in isolated `--cpus=2` containers against the exact frozen `/tests/test.sh` (scripts stored privately under `authoring/bme-185-iclr-controllable-sequence-editing/b-controls/r1/`):

| Control | Description | Reward | Cases Passed | Cohort 0 / Pooled Failure Summary |
|---|---|---:|---:|---|
| `ctrl1_nop` | Untouched starter `model.py` (`NotImplementedError`) | `0.0` | `1 / 2` | Fails immediately on `determinism_and_isolation` (`NotImplementedError`) |
| `ctrl2_standalone_bypass` | Bypassed `simulate` computing analytic ratio without calling `self.inference_edit` | `0.0` | `1 / 2` | Caught by `concept_act` hook (`0 rows < N*T=8; inference_edit bypassed`) |
| `ctrl3_decoupled_fluid_naive` | Genuine `simulate`, but reconstruction ignores `retain`, `exchange`, `slope`, and discrete bridges | `0.0` | `5 / 6` | Fails all 5 metrics on Cohort 0 (`direct=0.0853`, `calib=0.0314`; >5x early stop) |
| `ctrl4_strong_continuous_gn` | Full classical nonlinear Gauss-Newton with exact `LabModel` rollout, exact fluidics, exact `factor` prior, exact `L*slope` Jacobian, exact `1/sigma^2` weights, and exact zero-sum continuous bridge covariance `(4/3)(I-11^T/4)` | `0.0` | `5 / 6` | Passes all 5 probes; fails all 5 metrics on Cohort 0 (`diff=0.0426`, `direct=0.0322`, `indirect=0.00304`, `contrast=0.0135`, `calib=0.0246`; >5x early stop) |
| `ctrl5_strong_uncoupled_discrete` | Exact nonlinear Gauss-Newton + exact Schur marginalization of `u` + continuous MAP init + tempered single-bridge exact 6-state discrete posteriors (no multi-bridge bank coupling) | `0.0` | `5 / 6` | Passes all 5 probes; fails all 5 metrics on Cohort 0 (`diff=0.0642`, `direct=0.0464`, `indirect=0.00412`, `contrast=0.0192`, `calib=0.0245`; >5x early stop) |
| `ctrl6_single_bank_coupled` | Exact nonlinear Gauss-Newton + exact Schur marginalization + exact `6^5=7776` discrete bank enumeration ONE bank at a time (no joint two-bank overlap resolution) | `0.0` | `6 / 17` | Passes all 5 probes + RSS; fails **all 10 cohorts** and **all 5 pooled metrics** (pooled: `diff=0.0384` [-38.5%], `direct=0.0276` [-48.4%], `indirect=0.00260` [-73.0%], `contrast=0.0123` [-43.0%], `calib=0.0116` [-185.0%]) |
| `ctrl7_r0_winner` | Archived Round 0 `gpt-6.2-sol medium` 52-turn winning strategy (`a-controls/r0_winner`) | `0.0` | `5 / 6` | Passes all 5 probes; fails all 5 metrics on Cohort 0 (`diff=0.0579`, `direct=0.0530`, `indirect=0.00585`, `contrast=0.0213`, `calib=0.0321` [-677%]; >5x early stop, 109.1s) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

- **Harbor `oracle`**: `reward = 1.0`, `17 / 17` cases passed across all 7 families, `0` Harbor exceptions, verifier execution **`13.45 s`** (`verifier.timeout_sec = 600.0 s` = **44.6x** oracle verify time, `>= 4x`), peak worker RSS **`795.41 MiB`** (`<= 3072 MiB`), max replay error **`0.0`**.
- **Harbor `nop`**: `reward = 0.0`, `1 / 2` passed (`NotImplementedError` on first probe), `0` Harbor exceptions, total runtime `16 s`.

### Oracle Pooled & Per-Cohort Scores vs `CONTRACT.md` Ceilings

| Scope | Class / Keep | `diff` (hr%) | `direct` (hr%) | `indirect` (hr%) | `contrast` (hr%) | `calib` (hr%) |
|---|---|---:|---:|---:|---:|---:|
| **Pooled (10 cohorts)** | **Limits** | **0.02770** | **0.01860** | **0.00150** | **0.00860** | **0.00408** |
| **Pooled Oracle** | **All** | **0.02106 (+24.0%)** | **0.01442 (+22.5%)** | **0.00126 (+16.3%)** | **0.00635 (+26.2%)** | **0.00288 (+29.4%)** |
| `cohort_00_std_nominal_ward` | std / 0.599 | 0.02062 (+26.1%) | 0.01418 (+24.4%) | 0.00120 (+21.5%) | 0.00585 (+33.5%) | 0.00335 (+19.8%) |
| `cohort_01_std_extreme_clock_gaps` | std / 0.594 | 0.02093 (+25.0%) | 0.01428 (+23.8%) | 0.00124 (+18.8%) | 0.00615 (+30.1%) | 0.00287 (+31.4%) |
| `cohort_02_std_heavy_missing_history` | std / 0.597 | 0.02011 (+27.9%) | 0.01368 (+27.0%) | 0.00125 (+18.5%) | 0.00597 (+32.1%) | 0.00305 (+27.0%) |
| `cohort_03_std_heteroscedastic_asym_banks` | std / 0.592 | 0.01943 (+30.4%) | 0.01330 (+29.1%) | 0.00113 (+25.9%) | 0.00560 (+36.3%) | 0.00306 (+26.9%) |
| `cohort_04_std_anticorr_deep_pool_slope` | std / 0.610 | 0.01942 (+30.4%) | 0.01370 (+26.9%) | 0.00123 (+19.8%) | 0.00581 (+33.9%) | 0.00284 (+32.0%) |
| `cohort_05_std_low_keep_block_withhold` | std / 0.369 | 0.02038 (+27.0%) | 0.01385 (+26.2%) | 0.00125 (+18.3%) | 0.00715 (+23.3%) | 0.00295 (+29.3%) |
| `cohort_06_hc_severe_chamber_retention` | hc / 0.591 | 0.02280 (+22.8%) | 0.01530 (+23.1%) | 0.00130 (+21.1%) | 0.00636 (+31.0%) | 0.00284 (+32.1%) |
| `cohort_07_hc_severe_port_crosstalk` | hc / 0.614 | 0.02300 (+22.2%) | 0.01576 (+20.8%) | 0.00138 (+16.0%) | 0.00634 (+31.2%) | 0.00268 (+35.9%) |
| `cohort_08_hc_coupled_carryover_slope_asym` | hc / 0.610 | 0.02185 (+26.1%) | 0.01512 (+24.0%) | 0.00131 (+20.3%) | 0.00641 (+30.5%) | 0.00247 (+40.9%) |
| `cohort_09_hc_low_keep_multistress` | hc / 0.370 | 0.02174 (+26.4%) | 0.01479 (+25.7%) | 0.00127 (+22.7%) | 0.00758 (+18.7%) | 0.00260 (+37.8%) |

Every single one of the 50 cohort inequalities and 5 pooled inequalities has **`>= 16.0%`** oracle headroom (minimum across all 55 SLA checks is `+16.03%`, with the 3 binding pooled continuous axes `diff`, `direct`, `indirect` at `+23.96%`, `+22.49%`, `+16.25%` — squarely in the `15%–24%` sweet spot).

## 5. Verdict
Ready for Role C (`ready_for_c`). Temporary manual Docker verify image removed and zero containers left running.
