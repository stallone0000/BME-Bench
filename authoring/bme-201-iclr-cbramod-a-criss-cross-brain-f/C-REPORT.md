# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-201-iclr-cbramod-a-criss-cross-brain-f`

**Verdict**: `ready_for_luna`  
**Audit Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)
- **Seed & Paper Grounding**:
  - `seed_spec.json` confirms `pub_year = 2025` (ICLR 2025: *CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding*), `head_sha = b9e961003214326972c567eff390e75b0287e32a`.
  - `paper.pdf` exists on disk (valid PDF v1.7, 2.2 MiB) and `paper.txt` exists on disk (`138,221` chars, well above the `14,000` char minimum).
  - `PROVENANCE.md` explicitly maps Paper §§2–3, Figs. 2–5, Eqs. (1)–(12), and Appendices B–E to concrete upstream repository files (`models/cbramod.py`, `models/criss_cross_transformer.py`, `utils/util.py`, `pretrain_trainer.py`, `preprocessing/preprocessing_tueg_for_pretraining.py`).
- **Official Repository & Critical-Path Integration**:
  - `authoring/bme-201-iclr-cbramod-a-criss-cross-brain-f/upstream-repo/` exists at exact git HEAD `b9e961003214326972c567eff390e75b0287e32a`.
  - Direct source comparison confirms substantive critical-path integration:
    - `environment/stripes.py` integrates `TransformerEncoderLayer` and `TransformerEncoder` from `upstream-repo/models/criss_cross_transformer.py` (exact half-feature spatial/temporal criss-cross multihead self-attention split, pre-norm residuals, FFN).
    - `environment/instrument.py` integrates `PatchEmbedding`, `_weights_init`, and `ArrayModel` (renamed `CBraMod`) from `upstream-repo/models/cbramod.py` (3-layer Conv2d+GroupNorm(5,25)+GELU temporal branch, `rfft(..., norm='forward')` magnitude + linear spectral branch, `(19, 7)` depthwise asymmetric conditional positional encoding, zero `mask_encoding`, linear `proj_out`).
  - Critical-path execution is proven non-bypassable: `ctrl2_standalone_bypass` fails with `reward = 0.0` (`6 / 21` passed, `8 / 9` families failed), and `tests/run_grader.py` enforces byte-for-byte SHA-256 locks on protected prefixes of `stripes.py` (5068 B), `instrument.py` (3541 B), and full `bench.py` (622 B), plus direct independent-cotangent `pullback`/`transfer` probes.

## 2. Day-1 Anonymity, Hygiene & Task Configuration Audit (PASS)
- **Zero Provenance Leaks in Agent-Visible Files**: Scanned `instruction.md`, `task.toml`, and every file under `environment/` (`CONTRACT.md`, `Dockerfile`, `bench.py`, `instrument.py`, `smoke.py`, `stripes.py`) — zero leaks of paper title, authors, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, `CBraMod`, `criss-cross`, or `TUEG`. No task-root `README.md` exists.
- **Zero Infrastructure / Mirror / User Leaks in `tasks/`**: Scanned the entire `tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f/` tree — zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **License Notice Placement**: `tests/NOTICE` preserves the unmodified MIT copyright notice strictly inside hidden `tests/` (inaccessible to the agent during execution).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)
- **Authentic Neural-Signal Systems Computation**: Combines exact reverse-mode vector-Jacobian differentiation through the frozen dual time-frequency + criss-cross spatial-temporal EEG transformer with multi-trial inverse cortical dipole localization (`S` sparse rank-1 3D Cartesian blocks), ocular EOG & muscle EMG nuisance separation (`B U`), and faulty readout-line identification (`F`). Neither a JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Container & Resource Compliance**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, preserves default root user, bounds BLAS/OpenMP/Torch threads (`=2`; verifier enforces `TORCH_NUM_THREADS=1`), runs 100% offline deterministically on CPU, and peaks at `1332.17 MiB` RSS (`<= 3072 MiB` / `3 GiB` cap, `56.6%` memory headroom) in `61.14 s` (`9.8x` runtime margin vs `600 s`).

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **Non-Triviality & Anti-Recipe Check**: Joint nonconvex sparse rank-1 dipole support + S² orientation estimation coupled with nuisance projection and adversarial faulty-line rejection (including overloaded rank-1 regimes where `3S + H > M - R` makes unconstrained 3-DoF OLS strictly underdetermined). `CONTRACT.md` defines the forward model, hard checks, and CRLB scoring cleanly without leaking solver recipes.
- **100% Contract Fairness**: Every coordinate/unit convention (0-indexed, 200 Hz, 1 s patches, 100 µV scaling, CAR, Cartesian x-right/y-anterior/z-superior), calibration tolerance (`<= 3e-5`), hard invariant (`S` nonzero blocks, `s_2/s_1 <= 1e-6`, `|X| <= 25`, `|U| <= 40`, `|W(Xhat)| <= 100 µV`, exact top-`R` residual row-norm set with smaller-index tiebreak), exact CRLB denominator `||L J^+||_F`, and SLA threshold (`<= 1.22` mean, `<= 1.29` max across 12 recordings) is explicitly specified in `instruction.md` + `environment/CONTRACT.md`.
- **Competent Baseline Discrimination (`b-controls/controls_summary.json` & `run_controls.py`)**:
  - `ctrl1_nop`: `0.0` (`5 / 21`, 8/9 families failed).
  - `ctrl2_standalone_bypass`: `0.0` (`6 / 21`, 8/9 families failed).
  - `ctrl3_decoupled_naive`: `0.0` (`8 / 21`, 7/9 families failed).
  - `ctrl4a_strong_huber_3dof` (exact calibration + Huber-IRLS fault rejection + 3-DoF Block-OMP + 3-DoF OLS + SVD rank-1 truncation + `U` refit): `0.0` (`8 / 21`, 7/9 families failed — fails all 6 clinical regimes + SLA, max mean ratio `33.84`).
  - `ctrl4b_strong_pb_rank1_omp` (exact calibration + full-row `P_{B^\perp}` SVD fault drop + greedy rank-1 OMP + rank-1 ALS polish): `0.0` (`12 / 21`, 6/9 families failed — fails 5 clinical regimes + SLA, max mean ratio `30.89`).
  - `ctrl5_blind_independent_oracle` (Role B independent blind solver): `1.0` (`21 / 21`, max mean ratio `1.0081`).
- **Oracle Integrity**: `solution/solve.sh` and `solution/{stripes.inc,instrument.inc,inverse.py}` perform genuine batched autograd VJPs and subspace/MUSIC/Riemannian-tangent-Gauss-Newton inverse recovery; zero cheating or `/tests/` access.

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)
- **Harbor `oracle` receipt** (`synth/b-verify-jobs/bme-201-iclr-cbramod-a-criss-cross-brain-f-oracle/bme-201-iclr-cbramod-a-criss-cro__KWu9fQQ`):
  - `verifier/reward.txt == 1.0`, `result.json` `verifier_result.rewards.reward == 1.0`, `exception_info == null`.
  - `verifier/results.json`: `21 / 21` passed across all 9 families (`elapsed_sec = 61.142`, `peak_rss_mib = 1332.17`).
  - Aggregate 12-recording means: `0.9999–1.0081` vs `<= 1.22` (`17.4%–18.0%` headroom); maxes: `1.0203–1.0527` vs `<= 1.29` (`18.4%–20.9%` headroom) — all comfortably `>= 15%`.
- **Harbor `nop` receipt** (`synth/b-verify-jobs/bme-201-iclr-cbramod-a-criss-cross-brain-f-nop/bme-201-iclr-cbramod-a-criss-cro__eDPD7tp`):
  - `verifier/reward.txt == 0.0`, `result.json` `verifier_result.rewards.reward == 0.0`, `exception_info == null`, `5 / 21` passed (`elapsed_sec = 15.529`, `peak_rss_mib = 1252.91`).
- **Receipt Freshness**: Both trials share `task_checksum = fcd41ece9e332d4ea696c34f2bd13e249840a8c2efd4b13494fe3f78075eb4b9`; zero task files were modified after `2026-12-30T08:02:29.779002+00:00`.
- **Independent Ground-Truth Spot-Checks (executed inside `bmebench-base-neuro-signal:arm64`)**:
  1. **Protected Prefix SHA-256 Lock**: `stripes.py` (5068 B), `instrument.py` (3541 B), and `bench.py` (622 B) all match `tests/run_grader.py::PROTECTED` byte-for-byte.
  2. **CRLB Denominator Formula**: Verified `tests/crlb.py::compute_crlb_denominators` against an independently constructed brute-force orthonormal 90-D tangent-space basis matrix `||L J^+||_F` across all 5 linear readouts (`missing_voltage`, `fast_changes`, `source_components`, `nuisance_separation`, `clean_neural_telemetry`): max relative difference `1.98e-16`.
  3. **Hidden Recording Contract Invariants & Zero-Spectrum Derivative**: Verified `F2_overloaded_r1_01`, `F3_extreme_nuis_01`, and `F5_mask_fast_zero_01` satisfy CAR (`pilot_CAR <= 1.27e-6`, `basis_CAR <= 5.40e-7`), missing-patch-only readout support (`0.0`), and all three hard checks at ground truth (`HC1=True, HC2=True, HC3=True`); confirmed `grad(abs(rfft(0)))` is exact `0.0` and finite.
