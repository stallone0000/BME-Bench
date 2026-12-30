# Role B Blind Independent Verifier Report — `bme-217-neurips-brainomni-a-brain-foundati`

## 1. Verdict: `needs_a_repair`

The public task specification (`instruction.md`, `environment/CONTRACT.md`, `task.toml`, and `environment/**`) passes all Day-1 anonymity, upstream-authenticity, and contract-clarity audits:
- **Zero provenance/anonymity leaks** across `instruction.md`, `task.toml`, and `environment/**` (only the required MIT notices in `environment/LICENSE` remain intact).
- **Real-BME-Systems authenticity verified**: built directly on upstream EEG/MEG spatial forward/backward attention (`ForwardSolution` / `BackWardSolution` in `spatial.py`), multi-stage binary-sign residual vector quantization (`EuclideanCodebook` / `RVQ` in `codec.py`), `device.field`, and `losses.py`.
- **`environment/Dockerfile`** uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU caps, and snapshots frozen modules to `/opt/array/`.
- **`CONTRACT.md`** is mathematically self-consistent, unambiguous, and specifies exact generative physics, interfaces, hard limits, and all 5 pooled + 65 per-regime scoring ceilings.

However, under our blind independent hidden verifier (`tests/test.sh`, `tests/grade.py`, `tests/worker_harness.py`), **Role A's current oracle (`solution/spatial.inc` + `solution/codec.inc`) FAILS Harbor 0.28.0 verification (`reward = 0.0`, `79/82` pass, `3` fail) and exhibits severe codec under-performance (`< 2%` headroom on `mae_p` and `mae_d`, worse than a simple scalar `L`-weighted knapsack baseline on `mae_p`)**.

By contrast, an independent blind solver (`c0_blind_independent_opt`) implemented strictly from `CONTRACT.md` (before reading `solution/`) scores **`1.0` (`82/82` pass)** with **`14.8%–29.4%` pooled headroom** and **`16.8%–35.8%` worst-regime headroom** across all 5 continuous axes, while all 5 wrong controls fail `0.0`. Therefore, **only `solution/spatial.inc` and `solution/codec.inc` require repair** (`CONTRACT.md` and `environment/**` do NOT need changes).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files created under `tasks/bme-217-neurips-brainomni-a-brain-foundati/tests/`:
- `test.sh` (`chmod +x`): Harbor 0.28.0 entrypoint; enforces 2-thread BLAS/PyTorch caps, cleans temporary directories via `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written even on candidate crash/timeout.
- `grade.py`: Deterministic, offline hidden verifier (`allow_internet = false`) synthesizing 13 equally weighted clinical/physical regimes × 6 independent recordings = **78 scored recordings** + 3 boundary/edge probes + determinism/isolation probe (`82` mandatory pass/fail checks across 17 families).
- `worker_harness.py`: Runs the freshly assembled worker (`/opt/array/{device,losses,run}.py` + candidate's extracted `# BEGIN EDIT` ... `# END EDIT` regions from `spatial.py` and `codec.py`) as unprivileged user `nobody` (`UID 65534`) inside a read-only (`0555`) module directory isolated from `/workspace`, verifying zero stdout printing and zero input/leadfield mutation.

### Hidden Test Families (`17` Families, `82` Mandatory Checks)
1. `code_integrity_and_assembly` (4 checks): byte-identical regions outside `# BEGIN EDIT` / `# END EDIT`, AST single-method signature & 4-space indentation & zero decorators, untouched `/workspace/{device,losses,run}.py`, and unprivileged execution through `run.run` + `device.field` (`ForwardSolution`).
2. `interface_hard_limits_and_purity` (4 checks): finite `float64` `Z` of shape `(16, 512)` with `|Z| <= 10`, legal `int64` `words` of shape `(16, 64, 4)` with valid stages `0..3` (stage 3 only when stage 2 present) and `optional_bytes <= budget`, zero input mutation, zero stdout printing, and cross-process / post-batch determinism & stateless isolation.
3. **Thirteen Equally Weighted Adversarial Regimes (`R01`–`R13`, 65 checks = 13 × 5 metrics)**:
   - `R01_nominal_balanced`: Balanced mixed array `(22 EEG, 21 grad, 21 mag)`, standard 1–44 Hz spectra, moderate memory (`tap 0.12–0.35`, `lag 1–3`), 12% erasures, 22% faults (`tau 0.6–1.5`), budget `1120–1216`.
   - `R02_high_memory_lag`: Heavy sensor memory (`tap 0.35–0.48`, `lag 1–4`) with faster beta/gamma neural content (up to 54 Hz).
   - `R03_severe_broadband_ref`: Extreme drifting + broadband per-type reference (`drift ~15`, `broadband std ~9`, varying every sample).
   - `R04_heavy_block_faults`: Dense severe 16-sample block contact faults (`38%` of delivered blocks, strictly `< 50%`; `tau in [0.9, 2.0]`, strictly within `[0.5, 2.0]`).
   - `R05_subtle_mod_faults`: High-rate subtle/moderate block faults (`36%` delivered blocks, `tau in [0.5, 0.9]`), targeting sample-wise Huber IRLS vs 16-sample block variance inference.
   - `R06_heavy_burst_erasures`: Bursty multi-block packet losses (`28%` erasure rate, runs of 2–4 contiguous blocks) with `tap 0.20–0.42`.
   - `R07_tight_budget_1024`: Hard minimum capacity (`budget = 1024`, average 1.0 optional byte/packet) with heterogeneous source sensitivity (`col_sp = 2.2`).
   - `R08_high_budget_broadband`: Broadband neural spectra (up to 60 Hz, steep `ΔY`), high budget `1312–1440`.
   - `R09_narrowband_sparse`: Sparse narrowband oscillatory rhythms (~75% exact-zero DCT bins), stressing out-of-band spectral magnitude error `MAE(|F(P)| - |F(Y)|)`.
   - `R10_eeg_dominant_mix`: Skewed sensor mix `(40 EEG, 12 grad, 12 mag)`.
   - `R11_meg_dominant_mix`: Skewed sensor mix `(10 EEG, 27 grad, 27 mag)`.
   - `R12_clustered_absent_H`: Spatially clustered 16-channel outage (`H` concentrated in one hemisphere quadrant) stressing `RMS(L_H (Z - J))`.
   - `R13_deep_hetero_combined`: Combined stress with 3.3× heterogeneous background `sigma`, correlated dipole geometry (`cond 6–8`), `tap 0.25–0.45`, 28% faults, 16% erasures.
4. `pooled_sla_and_resource_budget` (6 checks): Arithmetic mean of all 13 regime scores against the 5 pooled ceilings (`0.0685`, `0.0685`, `0.172`, `0.103`, `0.219`) plus worker peak RSS `<= 3072 MiB`.
5. `boundary_and_edge_cases` (3 checks — hard-limits & stability only, excluded from 13-regime mean): `tap in {0.0, 0.5}` + `lag in {1, 4}` + `budget = 1024`; ultra-sparse 12-bin PSD + `budget = 1536`; zero-fault clean recording.

---

## 3. Exact Numeric Matrix: Oracle vs Independent Solver vs Wrong Controls vs Ceilings

All runs executed cleanly on 2 CPUs (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`) with zero Harbor exceptions.

| Candidate / Control | Reward | Pass / Total | Time (s) | Peak RSS (MiB) | Pooled `rms_z` (≤0.0685) | Pooled `rms_h` (≤0.0685) | Pooled `mae_p` (≤0.172) | Pooled `mae_f` (≤0.103) | Pooled `mae_d` (≤0.219) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle` (Role A current)** | **0.0** | **79/82** | 31.5 | 567.0 | `0.06170` (+9.9%) | `0.05521` (+19.4%) | `0.16965` (**+1.4%**) | `0.09730` (**+5.5%**) | `0.21625` (**+1.3%**) |
| **`c0_blind_independent_opt` (Role B blind ref)** | **1.0** | **82/82** | 62.2 | 557.2 | **`0.05451` (+20.4%)** | **`0.04837` (+29.4%)** | **`0.14649` (+14.8%)** | **`0.08312` (+19.3%)** | **`0.17927` (+18.1%)** |
| **Harbor `nop` / `c1_nop`** | **0.0** | **12/82** | 6.5 | 528.0 | `1.00032` (FAIL) | `1.09225` (FAIL) | `2.25715` (FAIL) | `0.43373` (FAIL) | `0.35193` (FAIL) |
| **`c2_standalone_bypass`** | **0.0** | **3/4** | 1.2 | — | blocked (`ModuleNotFoundError`) | — | — | — | — |
| **`c3_decoupled_nomem_unif`** | **0.0** | **13/82** | 61.6 | 557.3 | `0.31013` (FAIL) | `0.31604` (FAIL) | `0.28966` (FAIL) | `0.12784` (FAIL) | `0.27424` (FAIL) |
| **`c4a_strong_huber_lsca`** | **0.0** | **42/82** | 30.6 | 556.0 | `0.16862` (FAIL) | `0.14955` (FAIL) | `0.18795` (FAIL) | `0.10579` (FAIL) | `0.23199` (FAIL) |
| **`c4b_optrec_lsca_codec`** | **0.0** | **81/82** | 60.9 | 557.7 | `0.05451` (+20.4%) | `0.04837` (+29.4%) | **`0.16722`** (+2.8%) | `0.09779` (+5.1%) | `0.22529` (**FAIL**) |

### Worst-Regime Comparison (Role A Oracle vs Blind Independent Solver vs Regime Ceilings)

| Metric | Regime Ceiling | Role A `oracle` Worst Regime | Headroom | `c0_blind_independent_opt` Worst Regime | Headroom |
|---|---:|---|---:|---|---:|
| `rms_z` | `0.0880` | `0.15727` (`R04_heavy_block_faults`) | **-78.7% (FAIL)** | `0.06605` (`R13_deep_hetero_combined`) | **+24.9%** |
| `rms_h` | `0.1005` | `0.14447` (`R04_heavy_block_faults`) | **-43.7% (FAIL)** | `0.06456` (`R12_clustered_absent_H`) | **+35.8%** |
| `mae_p` | `0.1820` | `0.18763` (`R04_heavy_block_faults`) | **-3.1% (FAIL)** | `0.15134` (`R13_deep_hetero_combined`) | **+16.8%** |
| `mae_f` | `0.1100` | `0.10350` (`R04_heavy_block_faults`) | +5.9% | `0.08784` (`R09_narrowband_sparse`) | **+20.1%** |
| `mae_d` | `0.2390` | `0.22464` (`R02_high_memory_lag`) | +6.0% | `0.18612` (`R01_nominal_balanced`) | **+22.1%** |

---

## 4. Exact Defects & One-Pass Repair Guidance for Role A

### Defect 1: `ORACLE_SPATIAL_HEAVY_FAULT_BREAKDOWN` (`solution/spatial.inc`)
- **Reproducible counterexample**: `R04_heavy_block_faults` (seeds `217300..217305` in `tests/grade.py`: 38% delivered 16-sample blocks faulted, `tau ~ U(0.9, 2.0)`, `sigma ~ U(0.027, 0.050)` — 100% strictly compliant with `CONTRACT.md`). Role A `spatial.inc` gets `R04_rms_z = 0.15727 > 0.088` and `R04_rms_h = 0.14447 > 0.1005`, while `c0_blind_independent_opt` achieves `R04_rms_z = 0.0566` and `R04_rms_h = 0.0502`.
- **Root causes in `solution/spatial.inc`**:
  1. Line 32 initializes `step = 0` with `weights = p['valid'] / s**2` (zero fault downweighting). When 38% of blocks have `tau/sigma ~ 20–50`, the initial L2 estimate is severely corrupted and derails subsequent Huber/RMS fault detection.
  2. Line 57 hard-clamps `factor = np.maximum(factor, (s/1.2)**2)`, capping inferred fault std dev at `1.2` even though `CONTRACT.md` specifies faults up to `2.0` (underestimating variance by up to `2.78x`).
  3. Diagonal CG preconditioner (`maxiter=65`) without per-frequency `16x16` spatial block preconditioning converges slowly when `L` is correlated and `tap` is high.
- **Exact fix**:
  1. Initialize per-block variance robustly before iteration 0 (e.g., subtract per-type sample median across valid channels, compute within-block first-difference variance `0.5 * mean(diff(x_block)^2)` floored at `sigma^2`).
  2. Replace the heuristic `(s/1.2)^2` floor and power-10 gate with proper Empirical-Bayes / EM block variance inference over `tau in {0} U [0.5, 2.0]` (using `chi^2_16` block residual sum-of-squares `ss` to compute posterior expected precision `E[1 / (sigma^2 + tau^2) | ss]`, with zero arbitrary `1.2` cap).
  3. Use a batched per-frequency `16x16` spatial Gram preconditioner in whitened DCT coordinates (`u = C_hat / sqrt(psd)`) for fast, exact PCG convergence.

### Defect 2: `ORACLE_CODEC_WEAKER_THAN_SCALAR_BASELINE` (`solution/codec.inc`)
- **Reproducible counterexample**: Across all 78 hidden recordings (`tests/grade.py`), Role A's `solution/codec.inc` achieves only `+1.4%` headroom on `pooled_mae_p` (`0.16965 <= 0.172`) and `+1.3%` on `pooled_mae_d` (`0.21625 <= 0.219`), and actually **loses on `pooled_mae_p`** to a trivial `L`-weighted 0/1/2 knapsack scalar RVQ baseline (`c4b_optrec_lsca_codec`: `0.16722` vs `0.16965`). On `R07_tight_budget_1024` (seed `217600`, same `Z`), a simple scalar `L`-weighted + delta knapsack (`LSCA_DELTA`) beats `solution/codec.inc` on all three codec metrics (`P: 0.1739 vs 0.1772`, `F: 0.1002 vs 0.1027`, `D: 0.2231 vs 0.2284`). Moreover, scaling leadfields down enough to give `solution/codec.inc` `>= 15%` headroom (`rs ~ 0.95`) simultaneously lets both `LSCA_DELTA` and `L`-ignoring uniform RVQ (`UNIF`) pass `1.0` — proving the bottleneck is `solution/codec.inc`, not the verifier.
- **Root causes in `solution/codec.inc`**:
  1. Line 24 (`pick = assign(cost(errors))`) allocates the global `budget` without weighting by source field energy `gram[i, i] = ||L[:, i]||_2^2`, and line 37 (`remaining = p['budget'] - pick.sum() + pick[i].sum()`) equals `pick[i].sum()` once the budget is saturated, so optional bytes are **never reallocated across sources**.
  2. Lines 3–7 lock every packet's bits to memoryless nearest-level `self.encode(v)` prefixes instead of optimizing discrete levels jointly in field space `P = L Q` (`CONTRACT.md` explicitly allows any legal words without a nearest-entry constraint).
- **Exact fix**:
  1. Allocate packet depths `d[s, b] in {2, 3, 4}` globally across all `16 × 64` packets weighted by `||L[:, s]||_2^2 * (e_t + lam_d * e_delta)` using exact concave-hull / knapsack marginal gains.
  2. Perform field-domain joint discrete optimization across sources (`G = L^T L`, `16 × 16`) and adjacent samples (`Δ(LQ)`): fast L2 Gram coordinate descent (`e^T G e + lam_d * Δe^T G Δe`, O(16) per flip) followed by 1–2 exact L1 field-space refinement sweeps (`sum |E_t| + lam_d1 * sum |E_t - E_{t-1}|`), then pack the resulting discrete grid indices into legal RVQ stage bytes. This reduces `MAE(P-Y)`, `MAE(|F(P)|-|F(Y)|)`, and `MAE(ΔP-ΔY)` by ~15–20% and achieves `~15%–22%` headroom across all codec metrics while keeping total verification runtime ~50–65 s (`< 1/9` of the 600 s verifier timeout).
