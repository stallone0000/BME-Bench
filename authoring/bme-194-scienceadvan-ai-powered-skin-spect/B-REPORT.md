# Role B Independent Blind Verification Report (Round 2)

- **Task ID**: `bme-194-scienceadvan-ai-powered-skin-spect` (`T10_TDST`, `physics-robotics`)
- **Status**: `ready_for_c`
- **Verifier Artifacts**: `tasks/bme-194-scienceadvan-ai-powered-skin-spect/tests/test.sh`, `tasks/bme-194-scienceadvan-ai-powered-skin-spect/tests/verify.py`
- **Total Hidden Cases**: 45 across 8 distinct families (96 independent synthetic phantom pairs = 4 regimes × 24 pairs + 2-pair cross-process reversed-order renamed reproducibility run)

## 1. Blind Pre-Check & Real-BME-Systems Audit

1. **Strict Blind Independence**: Designed and implemented the complete physical forward simulator, 96-pair hidden benchmark generator, AST/hash anti-bypass checks, resource/process monitors, conservation-invariant checks, and frozen-encoder scorer (`tests/test.sh`, `tests/verify.py`) exclusively from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` prior to running Harbor `oracle` or inspecting `solution/`.
2. **Day-1 Anonymity & Hash Integrity**:
   - All 12 public files match the SHA-256 checksums published in `PUBLIC-HANDOFF.md`.
   - Zero provenance leaks (no paper title, authors, venue, DOI, arXiv, GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs) across `instruction.md`, `task.toml`, `environment/**` (including `frozen.bin` strings), and `tests/**`.
   - `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, and sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
3. **Real-BME-Systems Authenticity**:
   - Grounded directly in the real DKFZ TIVITA hyperspectral imaging pipeline (`hsi.py`, `DataPath.py`, `run_parameter_images.py`, `imaging.py`, and frozen ResNeSt-14d superpixel encoder `frozen.bin`).
   - Requires genuine end-to-end coupled physical inversion of split-arm line-scan acquisition, dose-dependent exponential deoxygenation (`power`) conserving total haemoglobin (`Ht = P₂ + P₃`), return translation/stretch (`d`, `a`) with biased tracker blocks, return filter drift (`q`), shared monitor pickoff colour bias (`b`), chromatic 5-tap inter-column PSF mixing (`psf`/`back_psf`), coupled per-band charge persistence (`C`) and saturable delayed light (`Z`) through turnaround (`turn`, `survival`), monitor spikes/single-strip blocks, and readout impulses/1023 channel defects.
4. **Contract Consistency**: All equations, binary layouts, hard bounds, conservation tolerances, frozen encoder conventions, and acceptance limits in `environment/CONTRACT.md` are unambiguous and mutually consistent.

## 2. Independent Hidden Verifier Architecture (8 Families, 45 Cases)

Executed inside the Harbor 0.28.0 `main` container via `/tests/test.sh` (cleanup guaranteed via `trap cleanup EXIT`, offline with zero network calls, isolated `/tmp` working directory, fresh generation with fixed seed `2026123002`, shuffled folder names `sample-000`..`sample-095` withholding regime membership):

| # | Family | Cases | Description |
|---|---|---:|---|
| 1 | `integrity_and_anti_bypass` | 6 | Pre/post SHA-256 of fixed files (`process.py`, `hsi.py`, `imaging.py`, `frozen.bin`), AST equality of `DataPath.py` & `run_parameter_images.py` outside `estimate_gain`/`recover` plus non-trivial body check, `python3 -IB /workspace/process.py` exit `0` within `960 s`, peak RSS `<= 3 GiB`, `0` child processes, CPU thread hygiene, all 384 input files immutable, exact binary float64 output byte counts. |
| 2 | `reproducibility_and_invariance` | 2 | Separate-process execution on 2 samples copied with new names (`sample-alpha01`, `sample-omega99`) in reversed order within `90 s`, `<= 3 GiB` RSS, `0` children, agreeing within `<= 1e-6` abs tol on every `gain` and `coeff` entry. |
| 3 | `physical_and_conservation_invariants` | 7 | Whole-field checks across all 96 pairs (inside & outside mask): finiteness, `G in [0.4, 2.5]`, `P in [0, 1]`, `Ht in [0.1, 1]`, stationarity `|Δ₀|, |Δ₁|, |Δ₄| <= 1e-7`, Hb mass balance `|Δ₂+Δ₃| <= 1e-7`, unidirectional transfer `Δ₂ <= 1e-7` and `-Δ₃ <= 1e-7`. |
| 4 | `regime_turnaround` | 6 | 24 pairs stressing long detector memory (`retention`, `turn`, `glow`, `lag`, `survival`) with balanced `power` and `q`; scored against all 6 Turnaround limits. |
| 5 | `regime_motion` | 6 | 24 pairs stressing return translation/stretch slips (`d`, `a`) with noisy `track`/`strain` and contiguous biased `track` blocks; scored against all 6 Motion limits. |
| 6 | `regime_chromatic` | 6 | 24 pairs stressing asymmetric wavelength-dependent 5-tap `psf`/`back_psf` over fine narrow vessels; scored against all 6 Chromatic mixing limits. |
| 7 | `regime_monitor` | 6 | 24 pairs stressing heavy monitor spikes, single-strip blocks, stronger pickoff bias `b`, readout impulses, and contiguous 1023 channel defects; scored against all 6 Monitor and readout limits. |
| 8 | `pooled_accuracy_and_encoder` | 6 | Arithmetic mean across all 4 regimes (96 pairs) for `Gain`, `Spectrum`, `Oxygen`, `Exchange`, `Detail`, and frozen ResNeSt-14d `Response` vs all 6 Pooled limits. |

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

All wrong controls were stored privately under `authoring/bme-194-scienceadvan-ai-powered-skin-spect/b-controls/r2/` and executed inside Docker (`--cpus=2`, 2-thread BLAS/OMP/Torch caps) against `/tests/test.sh`:

| Control | Description | Reward | Cases Passed | Pooled `Gain` / `Spectrum` / `Oxygen` / `Exchange` / `Detail` / `Response` | Failure Mode |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `1/3` | N/A (aborted pre-run) | Failed AST non-trivial body checks on `estimate_gain` and `recover` |
| `ctrl2_standalone_bypass` | Adds extra method outside `estimate_gain`, returns constant bounded arrays | `0.0` | `2/3` | N/A (aborted pre-run) | Caught by AST integrity check on `DataPath.py` |
| `ctrl3_decoupled_naive` | Witness-only `G` (ignores `b`), naive pixelwise inversion ignoring `Z`, PSF, motion, filter | `0.0` | `15/45` | `0.088334` / `0.039685` / `0.101206` / `0.134591` / `0.049231` / `0.149373` | Passed 15 structural/invariant checks; failed all 30/30 regime & pooled limits |
| `ctrl4_strong_competent_baseline` | Bug-free full Round-2 2-stage decoupled solver (Cauchy IRLS witness + specimen `b` debiasing + defect-cleaned `C`/`Z` de-memory + chromatic 5-tap PSF deconv + split-arm/return inverse warp using `track`/`strain`/`pilot` + Hb-conserving nonlinear endpoint extrapolation) | `0.0` | `15/45` | `0.001496` / `0.021274` / `0.080970` / `0.137310` / `0.062108` / `0.061162` | Passed 15 structural/invariant checks; failed all 30/30 regime & pooled limits (6/6 metrics across all 4 regimes) due to lack of end-to-end joint coupled forward optimization |
| `ctrl5_r1_winner` | Archived Round 1 winning strategy (`a-controls/r1_winner`) | `0.0` | `15/45` | `0.043761` / `0.035529` / `0.117693` / `0.163855` / `0.022001` / `0.142250` | Passed 15 structural/invariant checks; failed all 30/30 regime & pooled limits |

## 4. Native Harbor 0.28.0 Double Baseline & Headroom Table

Executed via native `harbor run -e docker` (`-a oracle` and `-a nop`):
- **Harbor `oracle`**: `reward = 1.0`, `45/45` cases passed, `0` exceptions, total job time `181 s`, verifier time **`164.06 s`** (`verifier.timeout_sec = 1440.0 s` -> **8.78×** safety margin, `>= 4×` satisfied).
  - Main 96-pair run: `93.14 s` (limit `960 s`), peak RSS `755.91 MiB` (limit `3072 MiB`), `max_children = 0`, `max_threads = 3`, `cpu_time = 92.87 s`.
  - Reproducibility 2-pair reversed-order renamed run: `1.98 s` (limit `90 s`), `max_abs_diff_gain = 0.0`, `max_abs_diff_coeff = 0.0` (limit `1e-6`).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, total job time `19 s`.

| Metric | Pooled (limit / headroom) | Turnaround (limit / hr) | Motion (limit / hr) | Chromatic (limit / hr) | Monitor (limit / hr) |
|---|---:|---:|---:|---:|---:|
| **Gain** | `0.000794` (`0.000977`, **+18.7%**) | `0.000850` (`0.001040`, **+18.2%**) | `0.000769` (`0.000974`, **+21.1%**) | `0.000736` (`0.000908`, **+18.9%**) | `0.000820` (`0.001039`, **+21.1%**) |
| **Spectrum** | `0.001939` (`0.003500`, **+44.6%**) | `0.002053` (`0.003795`, **+45.9%**) | `0.001725` (`0.003143`, **+45.1%**) | `0.002115` (`0.003551`, **+40.5%**) | `0.001865` (`0.003704`, **+49.6%**) |
| **Oxygen** | `0.009107` (`0.014909`, **+38.9%**) | `0.009529` (`0.016396`, **+41.9%**) | `0.008442` (`0.013611`, **+38.0%**) | `0.009099` (`0.014316`, **+36.4%**) | `0.009358` (`0.016132`, **+42.0%**) |
| **Exchange** | `0.009325` (`0.020035`, **+53.5%**) | `0.009318` (`0.021602`, **+56.9%**) | `0.008185` (`0.017665`, **+53.7%**) | `0.010452` (`0.019474`, **+46.3%**) | `0.009347` (`0.022500`, **+58.5%**) |
| **Detail** | `0.007885` (`0.011737`, **+32.8%**) | `0.008307` (`0.012637`, **+34.3%**) | `0.007268` (`0.010996`, **+33.9%**) | `0.008182` (`0.011901`, **+31.2%**) | `0.007785` (`0.012060`, **+35.5%**) |
| **Response** | `0.006151` (`0.011738`, **+47.6%**) | `0.006548` (`0.012732`, **+48.6%**) | `0.005568` (`0.010513`, **+47.0%**) | `0.006343` (`0.011900`, **+46.7%**) | `0.006145` (`0.012453`, **+50.6%**) |

Every continuous SLA clears `>= 15%` oracle headroom, with all 5 binding `Gain` ceilings sitting cleanly inside the `18.2%–21.1%` (`15%–24%`) sweet spot. Temporary Docker tag `bmebench-b-bme-194-scienceadvan-ai-powered-skin-spect:verify` has been removed with zero orphaned containers remaining.
