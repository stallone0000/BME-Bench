# Role B Independent Verification Report — `bme-304-midl-fluenceformer-transformer-dri`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Scanned `instruction.md`, `task.toml`, `environment/**`, and our independent `tests/**` for paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, and mirror URLs. Zero leaks (only standard Apache-2.0 URL boilerplate in `environment/LICENSE`).
- **Environment & Base Image**: `environment/Dockerfile` uses the authorized `bmebench-base-physics-robotics:arm64` image, keeps the default root user required by Harbor Codex, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Verified genuine biomedical systems task grounded in the upstream nine-field IMRT fluence prediction and alignment pipeline (`network.py` attention-augmented `FieldNet`, `losses.py` four-component field/correlation loss, `predict.py` angle-conditioned inference with frozen `field.f32`, and `predict_save.py` inference-time `recover` hook replacing oracle `align_pred_to_gt`).
- **Contract Consistency**: `CONTRACT.md` defines exact coordinates, units, forward dose-influence operator `A` (`12288 x 1728` CSR float64), MLC opening-fraction `aperture`, corrupted `drafts` (bijective permutation, independent lateral reflection, positive per-beam gain + planar log-gain tilt, relative/additive noise, impulsive spikes, zero-clipping, NaN readings/columns), incomplete noisy `dose` prior, exact float64 formulas for all 6 metrics plus linear-interpolated `D95`/`D2` safety quantiles, and inclusive pooled/regime/safety ceilings.

## 2. Independent Hidden Verifier Design (`tasks/bme-304-midl-fluenceformer-transformer-dri/tests/`)
Designed and built independently from `CONTRACT.md` prior to inspecting `solution/`:
- `tests/frozen_hashes.json`: SHA-256 locks for `/workspace/predict.py`, `/workspace/network.py`, `/workspace/losses.py`, and `/workspace/field.f32`.
- `tests/phantom_gen.py`: Deterministic on-the-fly 3D pelvic IMRT phantom generator producing **12 physical regimes x 12 cases = 144 independent cases** (zero disk fixtures, zero internet dependency):
  - **Physics**: 3D pelvic body contour, relative tissue density (soft tissue, femoral heads / high-density hip prosthesis, rectal gas cavities), PTV (including concave rectal-wrap geometries), disjoint OAR union (`rectum | bladder | hips`), radiological depth ray-integration along incident direction `(-sin θ, cos θ)`, finite lateral & longitudinal beamlet spot width CSR operator `A`, physical MLC fluence parameterization `F = aperture * M` solved via regularized IMRT inverse planning normalized to exact `mean(T[ptv]) == 1.0`, and frozen `predict.py:predict_patient_9_fluences` invoked on ray-mean projections of `(density, ptv, sampled_dose)` to produce `nominal`.
  - **12 Hidden Regimes**:
    1. `R01_standard_pelvis`: Baseline pelvic geometry, moderate modulation and noise.
    2. `R02_offcenter_obese`: Larger pelvic cross-section, shifted eccentric PTV, deeper radiological paths.
    3. `R03_concave_rectal`: Concave PTV notched around anterior rectal wall with elevated rectal sparing.
    4. `R04_hip_prosthesis`: High-density unilateral/bilateral femoral head / prosthesis heterogeneity (`rho = 2.45`).
    5. `R05_rectal_gas`: Low-density rectal/bowel gas cavities (`rho = 0.12-0.28`) perturbing radiological depth.
    6. `R06_aggressive_oar`: Strong OAR sparing weights and wide per-beam weighting dynamic range.
    7. `R07_unsorted_wrapped`: Large gantry jitter (`+-9 deg`), unsorted `angles`, and angles straddling the `0/360 deg` wrap.
    8. `R08_high_modulation`: Elevated internal leaf modulation amplitude and spatial complexity.
    9. `R09_extreme_gain_tilt`: Severe per-beam gain drift and 2D planar log-gain tilts in `drafts` with unsorted angles.
    10. `R10_missing_cols_impulses`: Lost detector columns (`1-2` NaN columns/beam), elevated NaN pixels, and high impulsive spike rate.
    11. `R11_sparse_noisy_dose`: Lower `valid` observation fraction (`0.73` + missing patches), higher correlated/independent dose errors and local dose failures.
    12. `R12_combined_stress`: Simultaneous heterogeneous anatomy, concave PTV, unsorted/wrapped jittered angles, strong gain/tilt, missing detector columns, impulses, and sparse/outlier-contaminated dose prior.
- `tests/isolated_worker.py` & `tests/run_verifier.py`:
  - Verifies SHA-256 byte-identity of all 4 frozen upstream files (`integrity_and_contract` family).
  - Loads `/workspace/predict_save.py` once in a fresh isolated Python 3 CPU process (`python3 -I`) with `/workspace` appended to `sys.path`, streaming only public inputs over private binary IPC file descriptors (preventing ground-truth memory/stack access and isolating candidate stdout/crashes).
  - Enforces output type/shape/dtype/finiteness/`[0, 4]` bounds on all 144 cases, `<= 3 GiB` worker RSS budget, and a fresh-process reversed-order 4-case repeatability/statelessness check (`repeatability_and_resources` family).
  - Evaluates all 6 pooled ceilings, all 6 max-regime ceilings (`quantitative_locks` family), and all 144 per-case `max(|ΔD95|, |ΔD2|) <= 0.021` safety bounds (`R01..R12` families), totaling **160 checks**.
- `tests/test.sh`: Clean `trap cleanup EXIT`, thread caps, crash-safe fallback ensuring `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written.

*Note on blind calibration*: An initial blind draft of `phantom_gen.py` omitted the MLC opening-fraction law `F = aperture * M` in the penumbra (allowing `F / aperture > 4` where `aperture ~ 0.05`). Fixing `phantom_gen.py` to enforce the physical `F = aperture * M` law and ray-mean `FieldNet` projection scaling immediately resolved the discrepancy without touching `solution/`.

## 3. Independent Wrong-Control Discrimination Matrix (Private in `b-controls/`)

| Control | Description | Reward | Checks (Pass/Total) | Regimes Failing >=2 Locks | Pooled Field (`<=0.057`) | Pooled Grad (`<=0.175`) | Pooled Struct (`<=0.00192`) | Pooled Energy (`<=0.0215`) | Pooled Dose (`<=0.00625`) | Pooled TDist (`<=0.00337`) | Safety Max (`<=0.021`) | Elapsed (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter returning `nominal` | **0.0** | 7 / 160 | 12 / 12 | 0.490217 | 1.167054 | 0.100563 | 0.275321 | 0.087970 | 0.222096 | 0.293410 | 46.6 |
| `ctrl2_standalone_bypass` | Standalone bypass + tampered `predict.py` | **0.0** | 0 / 1 | N/A (integrity fail) | — | — | — | — | — | — | — | 0.001 |
| `ctrl3_decoupled_pure_dose` | Full Huber dose inversion + `nominal` + `aperture`, ignoring `drafts` | **0.0** | 154 / 160 | 12 / 12 | 0.067615 | 0.244712 | 0.003683 | 0.014314 | 0.005462 | 0.002703 | 0.018331 | 81.1 |
| `ctrl4_strong_competent` | Full bug-free classical pipeline: NaN interp + 3x3 nanmedian + flip-aware Hungarian + Huber scalar gain + joint Huber dose/draft MAP + PTV norm (no planar log-gain tilt / iterative gain-MAP coupling) | **0.0** | 154 / 160 | 12 / 12 | 0.063839 | 0.220471 | 0.003160 | 0.015927 | 0.005278 | 0.002717 | 0.017929 | 103.6 |

All 4 independent wrong controls score `0.0`. Both `ctrl3_decoupled_pure_dose` and `ctrl4_strong_competent` fail 6/12 quantitative locks (Field, Gradient, and Structure on both pooled and regime-max locks) across all 12 physical regimes.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, `160 / 160` checks passed, verifier elapsed **`82.899 s`** (`verifier.timeout_sec = 600.0 s` = **`7.24x`** safety factor >= `4x`), worker peak RSS **`652.76 MiB`** (<= `3072 MiB`), repeatability max abs diff **`0.0`**.
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions, `7 / 160` checks passed, verifier elapsed **`50.531 s`**, worker peak RSS **`646.18 MiB`**.

### Oracle Headroom Table (Every Continuous SLA >= 15%)

| Metric | Lock Type | Ceiling | Harbor Oracle | Headroom | Harbor Nop |
|---|---|---:|---:|---:|---:|
| Field | Pooled | 0.05700 | 0.045247 | **+20.6%** | 0.490217 |
| Field | Worst Regime | 0.06200 | 0.050997 | **+17.7%** | 0.530050 |
| Gradient | Pooled | 0.17500 | 0.127740 | **+27.0%** | 1.167054 |
| Gradient | Worst Regime | 0.18000 | 0.141117 | **+21.6%** | 1.210570 |
| Structure | Pooled | 0.00192 | 0.001320 | **+31.2%** | 0.100563 |
| Structure | Worst Regime | 0.00225 | 0.001637 | **+27.2%** | 0.106379 |
| Energy | Pooled | 0.02150 | 0.017882 | **+16.8%** | 0.275321 |
| Energy | Worst Regime | 0.02720 | 0.020592 | **+24.3%** | 0.416511 |
| Dose | Pooled | 0.00625 | 0.004960 | **+20.6%** | 0.087970 |
| Dose | Worst Regime | 0.00705 | 0.005689 | **+19.3%** | 0.102101 |
| Target distribution | Pooled | 0.00337 | 0.002042 | **+39.4%** | 0.222096 |
| Target distribution | Worst Regime | 0.00375 | 0.002230 | **+40.5%** | 0.280958 |
| Safety `max(\|ΔD95\|, \|ΔD2\|)` | Per-Case Max (144) | 0.02100 | 0.011779 | **+43.9%** | 0.293410 |

## 5. Verdict
**`ready_for_c`** — Independent hidden verifier passes native Harbor `oracle=1.0` with `16.8%–43.9%` fair headroom across all continuous SLAs and `7.24x` timeout margin, fails native Harbor `nop=0.0`, and cleanly rejects all 4 independent wrong controls (`0.0`).
