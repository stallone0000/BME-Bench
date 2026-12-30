# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-171-ieeetmi-spirit-diffusion-self-cons`

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Defects**: None (`0`)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

- **Seed & Publication Metadata**: Verified `authoring/bme-171-ieeetmi-spirit-diffusion-self-cons/seed_spec.json` (`pub_year: 2025`, *IEEE Transactions on Medical Imaging* 44(2), 1019–1031, Feb 2025, DOI `10.1109/tmi.2024.3473009`, *"SPIRiT-Diffusion: Self-Consistency Driven Diffusion Model for Accelerated MRI"*).
- **Full-Text Paper Assets**:
  - `authoring/bme-171-ieeetmi-spirit-diffusion-self-cons/paper.pdf`: Exists and verified valid 13-page PDF (`2,972,125` bytes, LaTeX/pdfTeX).
  - `authoring/bme-171-ieeetmi-spirit-diffusion-self-cons/paper.txt`: Exists (`58,172` bytes / `1,623` lines, well above the `14,000`-char minimum).
- **Provenance Mapping (`PROVENANCE.md`)**: Explicitly maps paper sections, equations, and algorithms (II.A Eq. (1)–(2), III.A.1 Eq. (7)–(14), III.A.2 Eq. (15), III.A.3 Eq. (16), III.B Fig. 1 & Algorithm 1, IV.A–B, V.A/E/F, Appendices A–B) to exact upstream repo modules (`src/calibrate.py`, `utils/utils.py`, `sde_lib.py`, `sampling.py`, `losses.py`, `data_prepare/estimate_kernel.py`, `data_prepare/estimate_sos_map.py`) with a line-level excerpt ledger.
- **Official Upstream Repo Grounding**:
  - `authoring/bme-171-ieeetmi-spirit-diffusion-self-cons/upstream-repo/` exists with exact `git rev-parse HEAD` == `1b551ffa807344529e0678ccd2d1507d4ae326e2` (`https://github.com/zhyjsiat/spirit-diffusion`).
  - Spot-checked upstream source files against `environment/`: `src/calibrate.py` (`dat2AtA`, `im2row`, `calibrate_single_coil`, `calibrate`, `CalibrateRSC`), `utils.py` (`FFT2c`, `IFFT2c`, `orthogonal_csm`), and `sde_lib.py` (`Flow` geometric noise schedule, `discretize`, repeated coil-subspace projection, `CalibrateRSC.normal` drift) are genuinely ported onto the critical execution path.
  - Anti-bypass verified: Role B's `02_standalone_bypass` (monkey-patching `Flow.run` below `# EDIT BELOW`) fails immediately (`0.0`) due to bytecode fingerprinting against immutable headers and `sys.setprofile` execution tracing (`56` `Flow.discretize` steps in descending order `55..0`, `>= 56` `CalibrateRSC.normal` calls, `1` `CalibrateRSC.maps` call, `56` `Reverse.condition` calls).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Task Directory Scan**: Case-insensitive recursive grep across `tasks/bme-171-ieeetmi-spirit-diffusion-self-cons/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **zero** leaks of:
  - Paper title/method identifiers (`SPIRiT`, `Diffusion`), authors (`Cui`, `Chentao`, `Yanjie`, `Dong Liang`, `Hairong`), venue (`IEEE`, `TMI`), DOI (`10.1109`), arXiv (`2304.05060`), PubMed (`39361455`), or GitHub/GitLab URLs (`zhyjsiat`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, clean resource config (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, verifier timeout `600s`).
- **Workspace & Docker Cleanliness**: No `README.md`, `__pycache__`, `.pyc`, or stray temporary `bme-171` Docker images remain.

---

## 3. Real-BME-Systems Authenticity Check

- **Domain & Physics Authenticity**: Authentic multi-coil accelerated MRI parallel-imaging reconstruction coupling:
  1. ACS k-space self-consistency calibration (`dat2AtA`, `im2row`, Tikhonov kernel solve, circular image-domain normal operator `CalibrateRSC.normal`),
  2. Effective complex receiver sensitivity calibration under smooth coil amplitude/phase drift and unknown common object phase,
  3. 56-step discrete probability-flow reverse operator (`sde_lib.Flow.discretize`) with repeated `orthogonal_csm` coil-subspace projection, and
  4. Multi-segment k-space phase-ramp forward encoding (`phase_field`) with inaccurate monitor estimates for thin carotid-like vessel-wall imaging.
- **Container & Runtime Rules**:
  - `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, preserves default root user, sets deterministic single-threaded BLAS/OMP variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`).
  - Runs 100% offline, deterministically (`max_dX <= 1e-12`, `max_dP <= 1e-12` on `Scan A -> Scan B -> Scan A`), on CPU (`gpus = 0`, no `docker-compose.yaml` required), well within memory budget (`218.51 MiB` peak RSS vs `3072 MiB` limit) and wall-time budget (`58.70 s` vs `570 s` grader / `600 s` Harbor timeout; `10.2x` headroom).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **No Recipe Leakage / Non-Triviality**: `CONTRACT.md` defines coordinate conventions, forward model, interfaces, hard invariants, and error formulas/ceilings cleanly without revealing the oracle's algorithm (polynomial-basis effective coil phase/amplitude refinement with ACS truncation window, L-BFGS-B + iteratively refined segment poses, accelerated edge-adaptive Chambolle-Pock TV + quadrature imaginary-part damping).
- **Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **Unitary centered DFT & segmented phase-ramp encoding (`scoring.py` & `phantom_gen.py` vs `CONTRACT.md`)**: Verified `fft2c_unitary` matches `utils.fft` (unitary centered DFT with `1/sqrt(N)` per axis and negative forward exponent), `phase_field_exact` matches `exp(1j * (phi - 2*pi*(u*dy + v*dx)))` with `u=(i-N/2)/N`, `v=(j-N/2)/N`, and `missing_spectrum` computes `fX` and `fT` separately before subtraction on `U = (labels == -1)`.
  2. **Vessel neighborhood `W` & wrapped forward-difference `D` (`phantom_gen.py` & `scoring.py` vs `CONTRACT.md`)**: Verified `3x3` equal-area subpixel offsets `[-1/3, 0, 1/3]`, expansion of outer vessel ellipse semi-axes by `1.1` pixels prior to partial-volume smoothing, `>= 5` of `9` subpixel threshold for `W`, and wrapped one-pixel forward differences `np.roll(z, -1, axis=0/1) - z` indexed on `W` after differencing.
  3. **Hard invariants, edge cases & regime bounds (`verify.py`, `worker_runner.py`, `phantom_gen.py` vs `CONTRACT.md`)**: Verified exact SHA-256 prefix locks (`utils.py`: `79c7fd1d...`, `src/calibrate.py`: `ced9c77d...`, `sde_lib.py`: `a5255e49...`), zero-valued sampled-site edge scan (`labels >= 0` with `data == 0+0j`), input and `img_kernel` immutability, pose/iterate bounds, inclusive `<=` ceiling comparisons on all 5 metrics, and that all 12 hidden regimes (`R01..R12`, 96 graded scans) strictly respect `CONTRACT.md` bounds (`N in [64, 96]` even, `C in [4, 10]`, `A in [14, 22]` even, `J in [4, 12]`, `4 <= R <= 10`, `noise in [0.003, 0.015]`, `|dy|,|dx| <= 2`, `|phi| <= 1.6`, monitor error `<= 1.2 px / 1.0 rad`).
- **Oracle Integrity (`solution/solve.sh`)**: Verified `solve.sh` only modifies code below `# EDIT BELOW` in `src/calibrate.py` and `sde_lib.py`, does not access `/tests/` or external files, and preserves immutable headers byte-for-byte.
- **Competent Baseline Discrimination (`b-controls/`)**: Inspected `b-controls/run_controls.py` and `controls_summary.json`. Both genuinely competent classical baselines (`04_strong_competent_baseline`: SVD coil maps + local Gauss-Newton pose + L2 Laplacian; `05_strong_tv_acs_baseline`: Hann-windowed ACS coil maps blended with nominal + 2D coarse grid search + Gauss-Newton pose + Huber-TV prior) pass all 10 hard checks cleanly yet fail decisively (`reward = 0.0`, failing `13 / 14` families across all 12 regimes and 4 of 5 pooled metrics).

---

## 5. Verified Native Harbor 0.28.0 Receipts (Role B)

Inspected actual Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

| Run | Trial Directory | `reward.txt` | `exception_info` | Checks (`pass/total`) | Runtime | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `bme-171-ieeetmi-spirit-diffusion-self-cons-oracle/bme-171-ieeetmi-spirit-diffusion__sdmavcn` | **1.0** | `null` | **75 / 75** | 58.703 s | 218.51 MiB |
| **Nop** | `bme-171-ieeetmi-spirit-diffusion-self-cons-nop/bme-171-ieeetmi-spirit-diffusion__aoLq7Q5` | **0.0** | `null` | **23 / 75** | 37.221 s | 175.27 MiB |

### Verified Oracle Continuous Metric Headroom (`>= 15%` Required on All Axes)

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Worst Regime (`value / ceiling`) | Worst-Regime Headroom |
|---|---:|---:|---:|---|---:|
| Foreground | `0.031775` | `0.066800` | **52.4%** | `R02_high_acceleration` (`0.039658 / 0.080300`) | **50.6%** |
| Missing spectrum | `0.179767` | `0.219000` | **17.9%** | `R08_high_noise_low_snr` (`0.211327 / 0.254000`) | **16.8%** |
| Wall detail | `0.184048` | `0.260000` | **29.2%** | `R02_high_acceleration` (`0.245149 / 0.326000`) | **24.8%** |
| Phase quadrature | `0.003235` | `0.006400` | **49.5%** | `R08_high_noise_low_snr` (`0.004299 / 0.008150`) | **47.3%** |
| Acquisition | `0.026963` | `0.035900` | **24.9%** | `R08_high_noise_low_snr` (`0.039751 / 0.056000`) | **29.0%** |

All pooled and worst-regime continuous metrics clear the `>= 15%` fair oracle headroom bar with zero defects.

---

## 6. Scoring Breakdown & Decision

- Paper + Official Repo Grounding & Execution Path: **25 / 25**
- Anonymity & Hygiene: **20 / 20**
- Real-BME-Systems Authenticity & Container/Offline Compliance: **20 / 20**
- Fairness, Contract Precision, Anti-Shortcut & Competent Baseline Discrimination: **18 / 20** (strong classical baselines decisively fail 13/14 families; minor headroom spread between foreground/phase ~50% vs missing spectrum ~16.8% is well within fair limits)
- Native Harbor 0.28.0 Receipts & Hidden Suite Soundness: **13 / 15** (complete 75-check, 12-regime, 96-scan suite with bytecode/trace anti-bypass enforcement and clean `oracle=1.0`/`nop=0.0` receipts)

**Total: 96 / 100 — Approved (`ready_for_luna`).**
