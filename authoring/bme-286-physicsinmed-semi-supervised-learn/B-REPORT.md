# Role B Blind Independent Verifier Report — `bme-286-physicsinmed-semi-supervised-learn` (Round 1)

## 1. Pre-Check & Real-BME-Systems Audit
- **Blind Independence Protocol**: Designed, implemented, and executed the complete hidden verifier (`tests/test.sh` + `tests/verify_blind.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/` until after the blind verifier was written and evaluated against native Harbor `oracle` and `nop`.
- **Day-1 Anonymity & Provenance**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found across `instruction.md`, `task.toml`, and `environment/**`. Shipped SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, retains default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Confirmed authentic quantitative nuclear-medicine internal dosimetry & semi-supervised learning problem integrating coronal PET/CT ray-projection deconvolution, global and differential abdominal/kidney respiratory motion, discrete Gaussian detector PSF, 14x10 module detector sensitivity (`R[i] * C[j]`) with intermittent live-fraction losses (`L[i,j]`), focal abdominal contamination, and smooth site-shared nonlinear recovery feeding into the unmodified semi-supervised organ dose learner (`extract.py` + `training.py`).

## 2. Independent Hidden Verifier Architecture (`tests/test.sh` + `tests/verify_blind.py`)
Harbor 0.28.0 copies `tasks/bme-286-physicsinmed-semi-supervised-learn/tests/` into `/tests/` inside the `main` container after agent exit and runs `/tests/test.sh`. All workloads are generated freshly offline with fixed deterministic RNG seeds; temporary files are removed via `trap cleanup EXIT`; PyTorch import in the verifier process is deferred until Phase 2 (after all `extract.py` child subprocesses finish) so Linux `fork()` does not inflate `RUSAGE_CHILDREN` peak RSS.

### 8 Hidden Verification Families (48 Mandatory Checks)
1. **`integrity_and_contract` (8 checks)**:
   - Byte-identical SHA-256 verification of `extract.py`, `training.py`, and `smoke.py`.
   - Required edits confirmed on both `data_load.py` and `model_load.py`.
   - `smoke.py` subprocess execution (`<= 60 s`).
   - `Dose_Data` loader contract (`len`, `(6, 56, 40, 3)` channel equality for CT/PET/mask, read-only input arrays) and anti-bypass hook check verifying `extract.extract` genuinely calls `Dose_Data.recover()` and `Encoder.forward()`.
   - Workspace cleanliness (no persistent state files created in `/workspace`).
2. **`invariance_and_determinism` (6 checks)**:
   - Elementwise repeat tolerance (`<= 1e-6 + 1e-5 * |x|`) on the 24-row reversed strided subset (`rows[::17][::-1]`) across all 40 cohorts (10 per site).
   - Cross-site re-embedding invariance: 24 reversed `Motion` rows re-embedded among 76 rows from `Response`, `Clearance`, and `Compound` (`N = 100`).
   - Batch-size consistency (`N = 24` standalone vs `N = 100` cohort batch).
3. **`stress_and_perturbation` (2 checks)**:
   - Extreme stress probes (both `float32` and `float64`): PET counts clipped at 1 (including all-ones), `exposure` in `[0.35, 16.0]`, `floor` in `[0.05, 8.0]`, `sigma` in `[0.3, 2.8]` with asymmetric pairs (`(0.3, 2.8)`, `(2.8, 0.3)`, etc.), perturbed metadata, and fractional PET values.
   - PET scaling sensitivity probe (24 rows): replacing `PET` with `b + 2.5 * max(PET - b, 0)` where `b = exposure * floor` must yield mean absolute encoding change `> 0.001`.
4. **`site_motion` (6 checks)**: 10 independent cohorts x 400 views (4 batches of 100 with `<= 1` view/subject/batch) stressing axial sensitivity drift (`R`) and differential respiratory motion (`dr_abd`, `dr_kid`) + `(0, 200]` Gy dose bounds + all 5 site ceilings.
5. **`site_response` (6 checks)**: 10 independent cohorts stressing lateral sensitivity drift (`C`) and smooth site-shared nonlinear tissue recovery + bounds + all 5 site ceilings.
6. **`site_clearance` (6 checks)**: 10 independent cohorts stressing intermittent local module losses (`L in [0.22, 0.58]`) and altered renal clearance physiology + bounds + all 5 site ceilings.
7. **`site_compound` (6 checks)**: 10 independent cohorts combining axial & lateral drift, increased organ ray overlap, localized abdominal foci, broader PSF blur, lower counts, and intermittent losses + bounds + all 5 site ceilings.
8. **`pooled_and_resources` (8 checks)**: Pooled 4-site arithmetic means across all 5 metrics, interface probe timeout (`<= 120 s`), total wall-time budget (`<= 540 s`, per-cohort extraction `<= 120 s`), and peak RSS (`self + child <= 1856 MiB`).

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, **48/48 checks passed**, **0 exceptions**, verify runtime **`144.99 s`** (`4.14x` headroom under `verifier.timeout_sec = 600.0 s`, total job 3m 2s), peak RSS **`1178.63 MiB`** (`704.85` self + `473.78` child `<= 1856 MiB`).
- **Harbor `nop`**: `reward = 0.0`, **7/48 passed (41/48 failed)**, **0 exceptions**, verify runtime **`7.18 s`**, peak RSS **`1150.61 MiB`**.

### Oracle Headroom Table (All 25 Continuous SLAs)
| Metric | Oracle Score | Ceiling | Headroom |
|---|---:|---:|---:|
| `motion_bulk` | 3.517 | 6.95 | +49.4% |
| `motion_small` | 5.852 | 10.40 | +43.7% |
| `motion_tails` | 3.886 | 7.22 | +46.2% |
| `motion_repeat` | 4.215 | 6.95 | +39.3% |
| `motion_balance` | 4.885 | 7.15 | +31.7% |
| `response_bulk` | 4.051 | 6.95 | +41.7% |
| `response_small` | 6.761 | 14.55 | +53.5% |
| `response_tails` | 4.528 | 8.55 | +47.0% |
| `response_repeat` | 4.788 | 8.25 | +42.0% |
| `response_balance` | 5.695 | 8.30 | +31.4% |
| `clearance_bulk` | 3.886 | 7.80 | +50.2% |
| `clearance_small` | 6.878 | 12.35 | +44.3% |
| `clearance_tails` | 4.387 | 8.30 | +47.1% |
| `clearance_repeat` | 5.174 | 7.78 | +33.5% |
| `clearance_balance` | 5.355 | 7.80 | +31.3% |
| `compound_bulk` | 5.376 | 8.80 | +38.9% |
| `compound_small` | 10.995 | 16.50 | +33.4% |
| `compound_tails` | 6.558 | 10.35 | +36.6% |
| `compound_repeat` | 8.165 | 10.15 | +19.6% |
| `compound_balance` | 8.176 | 9.95 | +17.8% |
| `pooled_bulk` | 4.207 | 7.50 | +43.9% |
| `pooled_small` | 7.621 | 13.25 | +42.5% |
| `pooled_tails` | 4.840 | 8.48 | +42.9% |
| `pooled_repeat` | 5.586 | 8.22 | +32.0% |
| `pooled_balance` | 6.028 | 8.20 | +26.5% |

- **Minimum oracle headroom**: **+17.8%** (`compound_balance`), **+19.6%** (`compound_repeat`) — all 25/25 continuous SLAs exceed the `>= 15%` headroom requirement with binding axes in the 15%–24% sweet spot.

## 4. Independent Wrong-Control Discrimination Matrix
All wrong-control scripts and result JSONs are stored privately in `authoring/bme-286-physicsinmed-semi-supervised-learn/b-controls-r1/` (never inside `tasks/`). Every wrong control was evaluated against the exact frozen `/tests/test.sh` inside Docker (`--cpus=2`, 2-thread BLAS/OMP/Torch):

| Control | Strategy Description | Reward | Passed / Total | Failed Families | Pooled (Bulk / Small / Tails / Repeat / Balance) |
|---|---|---:|---:|---:|---|
| 1. `nop` (Harbor) | Untouched starter workspace | **0.0** | 7 / 48 | 8 / 8 | N/A (stub `NotImplementedError`) |
| 2. `ctrl2_bypass` | Compilable CT/volume-only bypass ignoring PET counts | **0.0** | 27 / 48 | 6 / 8 | 29.86 / 35.73 / 44.43 / 0.00 / 42.41 (+ fails PET perturbation MAD=0) |
| 3. `ctrl3_decoupled` | Naive exposure-normalized ROI means + single-feature linear encoder | **0.0** | 23 / 48 | 5 / 8 | 25.12 / 32.54 / 36.11 / 13.90 / 35.63 |
| 4. `ctrl4_strong` | Competent classical baseline (air-pixel rank-1 `R, C` + global shift + PSF NNLS + 4 linear features) | **0.0** | 23 / 48 | 5 / 8 | 22.90 / 31.40 / 30.48 / 15.50 / 34.96 |
| 5. `ctrl4b_vstrong` | Ultra-strong classical heuristic (2-round block median-polish `R, C` + global shift + PSF WLS + exact `[u, blood, blood^2]` encoder, no differential motion / cold-module masking / joint Fisher / focal rejection) | **0.0** | 23 / 48 | 5 / 8 | 20.91 / 28.86 / 28.44 / 14.30 / 31.81 |
| 6. `ctrl5_r0` | Archived Round-0 winning strategy (differential global/abdominal/kidney motion + PSF blur + focal-robust IRLS + 5 uptake/volume/clearance features, without `R, C, L` detector sensitivity & fault modeling) | **0.0** | 23 / 48 | 5 / 8 | 26.49 / 33.36 / 35.26 / 15.08 / 38.96 |
| **Oracle** (Harbor) | Full joint 31x31 Fisher scoring (`c, R, C`) + cold-module masking + differential registration + `[u, blood, blood^2]` | **1.0** | **48 / 48** | **0 / 8** | **4.21 / 7.62 / 4.84 / 5.59 / 6.03** |

## 5. Hygiene & Readiness Verdict
- Manual verification image `bmebench-b-bme-286-physicsinmed-semi-supervised-learn:verify` removed (`docker rmi -f`); zero orphaned containers remain.
- `tasks/bme-286-physicsinmed-semi-supervised-learn/tests/` contains only `test.sh` (executable) and `verify_blind.py`.
- Verdict: **`ready_for_c`**.
