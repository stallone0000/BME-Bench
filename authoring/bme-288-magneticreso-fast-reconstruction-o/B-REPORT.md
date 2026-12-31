# Role B Blind Independent Grader & Verification Report (Round 1)

- **Task ID**: `bme-288-magneticreso-fast-reconstruction-o`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu` (CPU offline deterministic calibration per `task.toml`)
- **Final Verdict**: `ready_for_c`

## 1. Pre-Check: Blind Independence, Anonymity & Real-BME-Systems Authenticity

- **Strict Blindness**: Designed and implemented the complete hidden verifier (`tests/workloads.py`, `tests/verify_suite.py`, `tests/test.sh`) strictly from `instruction.md`, `task.toml`, `PUBLIC-HANDOFF.md`, and `environment/**` without reading `solution/` until after the independent verifier was built and tested.
- **Public SHA-256 Integrity**: Verified all 9 public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/datasets.py`, `environment/engine.py`, `environment/grogify.py`, `environment/smoke.py`, `environment/worker.py`) match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Provenance Scan**: Zero paper titles, author/venue names, DOIs, arXiv IDs, GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, symlinks, or archives in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Docker & Base Image**: `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user (Harbor Codex compatible), and caps BLAS/OpenMP/PyTorch threads to 2.
- **Real-BME-Systems Authenticity**: Confirmed genuine multicoil motion- and off-resonance-corrupted gradient-echo MRI k-space gridding/calibration task wired directly through the upstream PyTorch reconstruction engine (`engine.geometry`, `engine.grid_data`, `engine.KernelBank`, `engine.conjugate_gradient`, `engine.reconstruct`), persistent binary-IPC worker boundary (`worker.py`), and spatial calibration class (`datasets.Calibration`, `grogify.calibrate`).
- **Contract Audit**: `CONTRACT.md` is unambiguous and mathematically self-consistent across all array shapes, Fourier conventions, bipolar navigator/pilot forward models, local tap-duplication noise bounds, and all 35 inclusive score ceilings.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The verifier runs natively inside the Harbor `main` container (`/tests/test.sh` -> `/tests/verify_suite.py` + `/tests/workloads.py`), requires zero internet access, cleans up temporary artifacts via `trap cleanup EXIT`, and writes structured `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.

### Hidden Test Families (10 Families, 46 Total Checks)

1. **`integrity_and_boundary` (4 checks)**: SHA-256 verification of untouched `engine.py` (`485b26567aeb...`) and `worker.py` (`f9b2270c80c0...`), plus presence of `datasets.py` and `grogify.py`.
2. **`independent_probe` (1 check, 60 s timeout)**: Isolated subprocess invoking `grogify.calibrate` on a full-size hidden scan (`N=32, L=20, C=8`), verifying via spy wrapper that `Calibration.estimate` is called at least once, returns a finite floating-point `(20, 32, 32)` array, matches the returned `field` within `<= 1e-10`, and obeys physical bounds.
3. **`worker_execution_and_limits` (6 checks)**:
   - Persistent `worker.py` execution across all **84** interleaved hidden scans (`45 s` per-request timeout, `540 s` suite budget).
   - Strict per-scan physical and numerical bounds on all 84 scans: finite dtypes/shapes, `max|field| <= 100 Hz`, `max|bank| <= 5`, and exact duplicate-tap correlated local noise gain `max_{i,l} sqrt(v[i,l]) <= 4`.
   - Repeat of scan 0 at the end of the suite in the same worker process confirming determinism and zero cross-scan state leakage (`max|Δfield| <= 1e-10` and `max|Δbank| <= 1e-10`).
   - Clean worker exit (`rc == 0`) within `10 s` of stdin EOF.
   - Combined scanner + worker peak resident memory `VmHWM <= 3072 MiB`.
   - Total suite wall time `<= 540 s` inside the `600 s` Harbor verifier timeout.
4. **Six Hidden Acquisition Regimes (`regime_*`, 14 independent scans each = 84 scans, 30 SLA checks)**:
   - `Respiratory`: Smooth breathing rigid motion + B0 drift + smooth electronic gain drift.
   - `Reposition`: Abrupt piecewise rigid head repositions (up to ±8.5° / ±0.06 FOV) + abrupt B0 and receiver gain jumps.
   - `Susceptibility`: Localized non-polynomial susceptibility lobes superimposed on smooth low-order background.
   - `LateEcho`: Extended imaging echo time (`te` up to `33 ms`), amplifying B0 phase gradients and field estimation errors.
   - `Coupling`: Strong complex off-diagonal receiver noise correlation (`cov` neighbor correlation + common-mode coupling) with elevated `sigma`.
   - `Intermittent`: Heavy missing data with contiguous holes in both `nav` and `pilot`, lower 5-echo anchor density (strictly majority 2-echo `(0,3)`/`(1,4)` pairs), higher single-echo full-circle phase outliers in `nav`, and heavier `0.32`-RMS channel impulses in `pilot`.
5. **`pooled_slas` (5 checks)**: Arithmetic mean across the 6 regime scores checked inclusively without rounding against the 5 pooled ceilings.

All 84 generated scans passed an independent invariant audit verifying every `CONTRACT.md` guarantee (unit coil map normalization, echo time windows, strictly majority 2-echo navigator pairs, `|F| <= 65 Hz`, zero-sum principal `log(G)` within `|Re| <= 0.40, |Im| <= 0.87`, HPD unit-diagonal `cov`, and positive denominators).

## 3. Wrong-Control Discrimination Matrix (7 Independent Controls)

All private control scripts are stored in `authoring/bme-288-magneticreso-fast-reconstruction-o/b-controls/r1/` (and `r1/old.sh` for the archived Round-0 winner) and executed against the exact final frozen verifier in throttled `--cpus=2` Docker containers:

| Control | Description | Pass / Total | Reward | Key Failing Families & Metrics |
|---|---|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `6 / 46` | `0.0` | Probe + worker crash + all 35 SLAs |
| `ctrl2_standalone_bypass` | Returns valid arrays directly, never calls `Calibration.estimate` | `17 / 46` | `0.0` | Fails `independent_probe` + all 28 accuracy SLAs (`Field=20.56`, `MC=1.097`) |
| `ctrl3_decoupled_static` | Ignores bipolar odd-echo affine phase `P`, pilot gain `G`, and `cov` | `10 / 46` | `0.0` | Fails bounds + all 35 SLAs (`Field=34.71`, `MC=1.650`, `NG=2.100`) |
| `ctrl4_strong_competent` | Bug-free classical baseline: bipolar `P` + 2/5-echo IRLS quadratic `B0` + robust IRLS pilot `G` + scout/dup-tap isotropic (`cov=I`) kernel | `37 / 46` | `0.0` | **9 failures across 5 families**: `Susceptibility` (all 5 axes: `Field=0.852/0.589`, `MC=0.0905/0.085`, `IM=0.0827/0.069`, `DT=0.1090/0.102`, `NG=0.916/0.845`), `Coupling` (`NG=0.674/0.58`), `Intermittent` (`Field=1.001/0.70`), `Reposition` (`NG=0.7331/0.733`), `Pooled` (`NG=0.759/0.742`) |
| `ctrl5_strong_l2pilot_nocov` | Non-parametric biharmonic `B0` + bipolar `P` + L2 non-robust pilot `G` + isotropic (`cov=I`) kernel | `43 / 46` | `0.0` | **3 failures across 3 families**: `Coupling` (`NG=0.677/0.58`), `Susceptibility` (`NG=0.900/0.845`), `Pooled` (`NG=0.750/0.742`) |
| `ctrl6_r0_winner` | Archived Round-0 winning strategy (`r1/old.sh`, scored `1.0` in Round 0) | `10 / 46` | `0.0` | Fails all 35 SLAs (`Field=36.91`, `MC=1.238`, `IM=1.039`, `DT=1.135`, `NG=1.092`) |
| `ctrl7_strong_full_diag_mmse` | Full biharmonic `B0` + bipolar `P` + robust IRLS pilot `G` + exact `cov` + scout weights, omitting only frequency-aware/coherent k-space shrinkage | `45 / 46` | `0.0` | Fails `Susceptibility_noise_gain` (`0.8811 > 0.845`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward.txt = 1.0`, `46 / 46` checks passed, `0` Harbor exceptions, verifier elapsed **`67.16 s`** (`verifier.timeout_sec = 600 s` is **`8.9×`** oracle verify time, well above `>= 4×`), peak memory **`652.86 MiB`** (`560.13 MiB` scanner + `92.73 MiB` worker, well below `3072 MiB`), repeat scan determinism `max_df = 0.0`, `max_db = 0.0`.
- **`nop`**: `reward.txt = 0.0`, `6 / 46` checks passed, `0` Harbor exceptions, total Harbor runtime `31 s`.

### Oracle Scores vs. Contract Ceilings & Fair Headroom Table

| Population | Field (val / lim / hr) | Multicoil (val / lim / hr) | Image (val / lim / hr) | Detail (val / lim / hr) | Noise gain (val / lim / hr) |
|---|---|---|---|---|---|
| **Pooled** | `0.4493 / 0.586 (+23.3%)` | `0.0621 / 0.0895 (+30.6%)` | `0.0528 / 0.0725 (+27.1%)` | `0.0804 / 0.103 (+22.0%)` | `0.5435 / 0.742 (+26.7%)` |
| **Respiratory** | `0.4397 / 0.590 (+25.5%)` | `0.0550 / 0.0870 (+36.8%)` | `0.0472 / 0.0710 (+33.6%)` | `0.0758 / 0.100 (+24.2%)` | `0.5648 / 0.780 (+27.6%)` |
| **Reposition** | `0.4560 / 0.609 (+25.1%)` | `0.0554 / 0.0865 (+35.9%)` | `0.0475 / 0.0705 (+32.7%)` | `0.0752 / 0.102 (+26.3%)` | `0.5617 / 0.733 (+23.4%)` |
| **Susceptibility** | `0.4459 / 0.589 (+24.3%)` | `0.0603 / 0.0850 (+29.1%)` | `0.0522 / 0.0690 (+24.3%)` | `0.0842 / 0.102 (+17.4%)` | `0.6452 / 0.845 (+23.6%)` |
| **LateEcho** | `0.3976 / 0.550 (+27.7%)` | `0.0805 / 0.1040 (+22.6%)` | `0.0682 / 0.0840 (+18.8%)` | `0.0950 / 0.116 (+18.1%)` | `0.5831 / 0.800 (+27.1%)` |
| **Coupling** | `0.4340 / 0.570 (+23.9%)` | `0.0520 / 0.0830 (+37.4%)` | `0.0436 / 0.0650 (+32.9%)` | `0.0663 / 0.094 (+29.5%)` | `0.3465 / 0.580 (+40.3%)` |
| **Intermittent** | `0.5225 / 0.700 (+25.4%)` | `0.0697 / 0.1050 (+33.7%)` | `0.0583 / 0.0850 (+31.4%)` | `0.0857 / 0.118 (+27.4%)` | `0.5600 / 0.780 (+28.2%)` |

- **Minimum oracle headroom across all 35 continuous SLAs**: **`+17.4%`** (`Susceptibility_detail`), with binding axes cleanly inside the `17.4%–24.3%` fair headroom band.
- **Docker Hygiene**: Temporary image `bmebench-b-bme-288-magneticreso-fast-reconstruction-o:verify` removed; zero orphaned containers remain.
