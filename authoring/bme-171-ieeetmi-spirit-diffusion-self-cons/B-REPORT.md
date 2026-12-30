# Role B Independent Blind Verifier Report — `bme-171-ieeetmi-spirit-diffusion-self-cons`

## 1. Pre-Check & Authenticity Audit

- **Blind Independence**: Designed and implemented the full hidden verifier suite (`tests/phantom_gen.py`, `tests/scoring.py`, `tests/worker_runner.py`, `tests/verify.py`, `tests/test.sh`) and ran all initial wrong controls strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before inspecting `solution/solve.sh`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 9 public files match the SHA-256 digests in `PUBLIC-HANDOFF.md`; zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, mirror URLs, or private paths exist in any public or verifier file.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets deterministic single-threaded BLAS/OMP variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and runs on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`) exactly as specified by `CONTRACT.md` and `task.toml`.
- **Real-BME-Systems Authenticity**: Authentic multi-coil MRI self-consistent parallel imaging (`CalibrateRSC` SPIRiT kernel `dat2AtA`/`im2row`/`calibrate`/`normal` + `Flow` 56-step discrete reverse operator in `sde_lib.py` + unitary centered DFT / coil subspace projection / multi-segment phase-ramp forward operator in `utils.py`).
- **Contract Consistency**: `CONTRACT.md` is unambiguous across coordinates, unitary centered DFT, segment phase model, `3x3` equal-area subpixel `W` definition, wrapped forward-difference `D`, all 5 error formulas, pooled/regime inclusive ceilings, and hard isolation/resource rules.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-171-ieeetmi-spirit-diffusion-self-cons/tests/`)

Harbor 0.28.0 main-container verifier (no separate `tests/Dockerfile`):

- **`test.sh`**: Creates `/logs/verifier`, stages a cleaned temporary directory via `trap cleanup EXIT`, runs `verify.py` under `timeout 570` with single-threaded NumPy/SciPy, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written even on candidate crash/timeout.
- **`verify.py` + `worker_runner.py`**:
  - Validates exact SHA-256 integrity of `utils.py` (`79c7fd1d...`) and the immutable headers up to `# EDIT BELOW\n` in `src/calibrate.py` (`ced9c77d...`) and `sde_lib.py` (`a5255e49...`).
  - Copies only those 3 files plus an empty `src/__init__.py` into a fresh `mktemp -d` staging directory and launches a persistent isolated worker subprocess (`python3 -I`) with `/workspace` stripped from `sys.path` and `sys.stdout` redirected to `sys.stderr` (protecting binary IPC).
  - Verifies bytecode/code-object equality of all fixed symbols (`utils.*`, `CalibrateRSC.{__init__,forward,adjoint,normal}`, `sde_lib.{field,Flow.*,reconstruct}`) against a clean compilation of the immutable headers at import time and after every scan (blocks import-time and runtime monkey-patching).
  - Profiles a hard-check scan (`sys.setprofile`) to verify genuine execution through the upstream engine (`Flow.discretize` x 56 in descending order `55..0`, `CalibrateRSC.maps` x 1, `CalibrateRSC.normal` >= 56, `Reverse.condition` x 56), `cal.img_kernel` immutability, and receiver normalization `<= 1e-7`.
  - Tests input immutability on every scan, an edge scan with exact `0+0j` measured sites (`labels >= 0`), determinism & zero cross-scan leakage (`Scan A -> Scan B -> Scan A`, `max diff <= 1e-12`), clean persistent-worker EOF shutdown within `10s`, no stray files written, peak RSS `<= 3072 MiB`, and wall time `<= 570s`.
- **`phantom_gen.py` + `scoring.py`**:
  - Generates 12 distinct adversarial clinical/physical regimes x 8 independent planes each (`96` graded scans) strictly within `CONTRACT.md` bounds (`N` even in `[64, 96]`, `C in [4, 10]`, `A` even in `[14, 22]`, `J in [4, 12]`, `4 <= N^2/|M| <= 10`, `noise in [0.003, 0.015]`, `|dy|,|dx| <= 2`, `|phi| <= 1.6`, monitor errors `<= 1.2 px / 1.0 rad`, zero temporal smoothness across segment IDs, smooth phased-array coils over the 4–6 cm FOV with coil-dependent amplitude/phase drift and smooth common object phase, `3x3` equal-area subpixel tissue + thin bright vessel walls around dark eccentric lumens with exact pre-smoothing `W`).
  - Evaluates all 5 metrics in double precision (`foreground`, `missing_spectrum`, `wall_detail`, `phase_quadrature`, `acquisition`) per regime (mean of 8 planes) and pooled (mean of 12 regime means), totaling **75 mandatory hidden checks** across **14 families** (`H00_hard_checks`: 10, `R01..R12`: 12 x 5 = 60, `P00_pooled_sla`: 5).

---

## 3. Hidden Regimes (12 Physical/Clinical Families x 8 Planes = 96 Scans)

| Regime | N | C | ACS | J | Accel R | Noise | Primary Adversarial Stress |
|---|---:|---:|---:|---:|---|---|---|
| `R01_baseline_carotid` | 72 | 6 | 18 | 6 | 5.2–6.2 | 0.0055–0.0075 | Balanced carotid vessel wall reference |
| `R02_high_acceleration` | 80 | 8 | 16 | 8 | 8.2–9.5 | 0.0048–0.0066 | High undersampling (`R` up to 9.5), variable-density scattered |
| `R03_severe_coil_drift` | 72 | 6 | 18 | 6 | 5.2–6.2 | 0.0055–0.0075 | Severe coil amplitude/phase drift + common phase mismatch |
| `R04_large_motion_monitor_err` | 76 | 6 | 18 | 8 | 5.2–6.4 | 0.0055–0.0075 | Large shifts (`<=1.95` px), phases (`<=1.55` rad), monitor err (`<=1.15` px / `0.95` rad) |
| `R05_low_coil_compact` | 64 | 4 | 16 | 5 | 4.8–5.8 | 0.0050–0.0070 | Compact `64x64` grid with minimum 4-coil array redundancy |
| `R06_large_fov_many_coils` | 96 | 10 | 22 | 10 | 6.2–7.4 | 0.0050–0.0070 | Max `96x96` grid, 10 coils, 10 segments, interleaved bands |
| `R07_narrow_acs_calibration` | 80 | 6 | 14 | 6 | 5.8–7.0 | 0.0050–0.0070 | Minimal `14x14` ACS calibration window with coil drift |
| `R08_high_noise_low_snr` | 72 | 6 | 20 | 6 | 5.0–5.8 | 0.0102–0.0126 | Elevated Gaussian noise stressing SNR vs wall/spectrum detail |
| `R09_thin_eccentric_vessels` | 84 | 8 | 18 | 8 | 5.8–7.0 | 0.0050–0.0070 | Thin eccentric vessel walls (`0.82–1.25` px) + textured tissue |
| `R10_many_segments_fragmented` | 80 | 8 | 18 | 12 | 5.5–6.8 | 0.0052–0.0072 | Max 12 scattered uncorrelated segments with large jumps |
| `R11_strong_phase_topology` | 76 | 7 | 18 | 7 | 5.5–6.6 | 0.0052–0.0072 | Steep smooth object phase + relative coil phase ramps |
| `R12_compound_stress` | 88 | 8 | 16 | 10 | 7.0–8.2 | 0.0075–0.0098 | Combined high R, noise, coil drift, large motion, thin walls |

---

## 4. Wrong-Control Discrimination Matrix (5 Independent Controls in `b-controls/`)

All 5 controls were executed fresh in isolated Docker (`--cpus=2 --memory=4096m`) via `/tests/test.sh`:

| Control | Description | Reward | Checks (Pass/Total) | Failed Families | Pooled FG (`<=0.0668`) | Pooled MS (`<=0.219`) | Pooled WD (`<=0.260`) | Pooled PQ (`<=0.00640`) | Pooled ACQ (`<=0.0359`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_nop` | Untouched starter workspace | **0.0** | 23 / 75 | 13 / 14 | 0.12908 (FAIL) | 0.88771 (FAIL) | 0.77092 (FAIL) | 0.06471 (FAIL) | 0.03041 (PASS) |
| `02_standalone_bypass` | Monkey-patches `Flow.run` below `# EDIT BELOW` | **0.0** | 3 / 4 | 1 / 1 (aborted at import) | — | — | — | — | — |
| `03_decoupled_static` | SVD coil maps + Huber-TV, static `monitor` pose | **0.0** | 20 / 75 | 13 / 14 | 0.11168 (FAIL) | 0.67949 (FAIL) | 0.74387 (FAIL) | 0.03789 (FAIL) | 0.04713 (FAIL) |
| `04_strong_competent_baseline` | SVD coil maps + local GN pose + L2 Laplacian score | **0.0** | 23 / 75 | 13 / 14 | 0.11696 (FAIL) | 0.77742 (FAIL) | 0.75190 (FAIL) | 0.04455 (FAIL) | 0.02676 (PASS) |
| `05_strong_tv_acs_baseline` | Hann-ACS coil maps + 2D coarse+GN pose + Huber-TV | **0.0** | 32 / 75 | 13 / 14 | 0.07715 (FAIL) | 0.46852 (FAIL) | 0.54347 (FAIL) | 0.02267 (FAIL) | 0.02778 (PASS) |

Both strong classical baselines (`04` and `05`) pass 10/10 hard checks cleanly yet fail **4 of 5** pooled metrics and **13 of 14** families decisively.

---

## 5. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Oracle Headroom

| Baseline | Harbor Reward | Exceptions | Checks Passed | Verify Time | Timeout Ratio (`600s / t`) | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | 0 | **75 / 75** | **58.70 s** | **10.2x** (`>= 4x`) | **218.5 MiB** (`<= 3072`) |
| `nop` | **0.0** | 0 | **23 / 75** | **37.22 s** | — | **175.3 MiB** |

### Oracle Continuous SLA Headroom Table

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Regime Ceiling | Worst-Regime Headroom | Worst Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| Foreground | 0.031775 | 0.066800 | **52.4%** | 0.039658 | 0.080300 | **50.6%** | `R02_high_acceleration` |
| Missing spectrum | 0.179767 | 0.219000 | **17.9%** | 0.211327 | 0.254000 | **16.8%** | `R08_high_noise_low_snr` |
| Wall detail | 0.184048 | 0.260000 | **29.2%** | 0.245149 | 0.326000 | **24.8%** | `R02_high_acceleration` |
| Phase quadrature | 0.003235 | 0.006400 | **49.5%** | 0.004299 | 0.008150 | **47.3%** | `R08_high_noise_low_snr` |
| Acquisition | 0.026963 | 0.035900 | **24.9%** | 0.039751 | 0.056000 | **29.0%** | `R08_high_noise_low_snr` |

Every pooled and per-regime continuous SLA has fair oracle headroom strictly `>= 15%` (with the binding axes in the `16.8%–24.9%` sweet spot).

## 6. Hygiene & Verdict

- Temporary verification image `bmebench-b-bme-171-ieeetmi-spirit-diffusion-self-cons:verify` removed (`docker rmi -f`) and verified absent.
- No `__pycache__`, temporary files, or wrong-control artifacts exist under `tasks/bme-171-ieeetmi-spirit-diffusion-self-cons/`.
- **Verdict**: `ready_for_c`.
