# Role B Blind Independent Grader & Real-BME-Systems Verification Report

- **Task ID**: `bme-213-nature-a-universal-log-for-medical` (`T11_BHI`, `neuro-signal`)
- **Status**: `ready_for_c`
- **Harbor 0.28.0 Double Baseline**: `oracle = 1.0` (`87/87` checks pass, `0` exceptions, `56.48s` in-container verify / `78s` total Harbor job, `284.78 MiB` peak combined RSS), `nop = 0.0` (`3/4` checks pass, `0` exceptions)
- **Timeout Safety Margin**: `verifier.timeout_sec = 600.0s` (`10.6x` oracle verify time `56.48s`, exceeding the `>= 4x` requirement)

---

## 1. Pre-Check: Blind Independence, Anonymity & BME Authenticity

1. **Public Surface Integrity**: Verified all 9 public SHA-256 checksums in `PUBLIC-HANDOFF.md` (`instruction.md`, `task.toml`, and all 7 files in `environment/`) match byte-for-byte.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Automated regex and manual inspection of `instruction.md`, `task.toml`, and `environment/**` confirmed zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` with default root user and 2-thread BLAS/OMP caps.
3. **Real-BME-Systems Authenticity**: The task is grounded directly in the real upstream clinical retrospective pulse audit module (`environment/audit.py`: Ablett-score progression alert stratification, median beat synthesis, correlation-distance medoid window selection, and central-cycle overlay extraction) coupled with nonlinear, multi-delay, time-varying optical PPG contact-motion cancellation and missing-span reconstruction (`waveforms.py`, `beat_overlay.py`, `replay.py`). `CONTRACT.md` is unambiguous and consistent with `audit.py` and `replay.py`.
4. **Blind Verifier Construction**: The hidden verifier (`tasks/bme-213-nature-a-universal-log-for-medical/tests/test.sh` and `tests/grade.py`) was independently designed and written strictly from `CONTRACT.md` and `environment/**` before inspecting `solution/`. After an initial blind Harbor run revealed that the verifier's first smooth-gain frequency upper bound (`0.046 Hz`) exceeded the smooth multi-second variation represented by degree-5 Legendre polynomials, `gen_smooth_gain` was calibrated to smooth multi-second variation (`0.013–0.026 Hz`, 1–2 zero crossings over 30 s) and electronic noise/motion intensity tuned so the oracle hits a fair `20%–29%` headroom band while all wrong controls—including an ultra-strong 1-pass curvature baseline—fail `0.0`.

---

## 2. Independent Hidden Verifier Architecture (`tests/test.sh` + `tests/grade.py`)

- **Harbor Main-Container Architecture**: No `tests/Dockerfile`; `test.sh` runs offline inside the main container, enforces 2-thread BLAS/OMP caps, cleans temporary files via `trap cleanup EXIT`, catches candidate crashes/timeouts cleanly, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **Fresh Isolated Execution**: All 91 admissions (2,184 windows = 1 validity/linkage torture admission + 10 scored regimes × 9 admissions × 24 recordings) are generated freshly in memory from fixed seed `MASTER_SEED = 2026123101` and streamed to the candidate via persistent `python3 /workspace/replay.py` subprocesses (`60s` per exchange, `480s` main worker, `120s` fresh determinism worker, `<= 3072 MiB` combined RSS).
- **15 Hidden Verification Families (87 Total Checks)**:
  1. `integrity_and_contract` (3 checks): SHA-256 anti-tamper verification of `/workspace/replay.py` and `/workspace/audit.py`; presence of entry modules. Scoring imports verified `audit.py` directly (`strata`, `Archive`).
  2. `validity_and_linkage_torture` (2 checks): Admission 0 (unscored) testing out-of-order rows, arbitrary shuffled negative/gapped DataFrame indices, multi-revision promotion/demotion, authoritative null reasons, `alert <-> stable` kind flips, exact duplicate revisions, non-null junk in opposite-field columns, case-sensitive reason rules, exact boundaries (`T-21600`, `T`, `T±21601`, `T+21600`, `299s` vs `300s` from excluded alerts), non-chronological IDs, edge `NaN`s touching samples `0` and `2999`, zero-coupling recordings, wide linear scale range (`0.15x–60x`), and extreme HR bounds (`71–160 bpm`).
  3. `r00_balanced_clinical` (7 checks): Balanced multi-mechanism linear + quadratic + cross-axis delayed motion, smooth time-varying gains, moderate gaps, HR `74–148 bpm`.
  4. `r01_harmonic_collision` (7 checks): In-band contact motion colliding directly with cardiac fundamental `f_HR` and `2*f_HR`.
  5. `r02_quadratic_cross_axis` (7 checks): Dominant 2nd-order self-axis (`m1^2, m2^2`) and cross-axis (`m1*m2`) pressure coupling (`2x` linear).
  6. `r03_wide_asymmetric_delays` (7 checks): Spread independent integral delays across `[0, 10]` samples (`0–100 ms`).
  7. `r04_sign_reversing_gains` (7 checks): Smooth signed coupling gains reversing polarity across the 30 s window.
  8. `r05_motion_transients` (7 checks): Repeated brief contact motion jolts/transients coupled nonlinearly with independent delays + strong baseline wander.
  9. `r06_overlapping_dropouts` (7 checks): Up to 10 lost spans of 8–12 samples with high overlap probability during motion episodes.
  10. `r07_tachycardia_surge` (7 checks): High instantaneous rates (`132–158 bpm`) with dynamic HR sweeps and respiratory modulation.
  11. `r08_bradycardia_reflection` (7 checks): Low pulse rates (`71–90 bpm`) with prominent dicrotic reflection/notch and strong baseline wander.
  12. `r09_compound_adversarial` (7 checks): Simultaneous compound stress (strong linear+quadratic+cross-axis, delays `0–10`, sign-reversing gains, transients, overlapping dropouts, harmonic overlap).
  13. `pooled_sla` (5 checks): Unrounded `float64` hierarchical means over 24 recordings -> 9 admissions -> 10 regimes against all 5 pooled limits.
  14. `deterministic_replay` (3 checks): Fresh `replay.py` worker reproducing `(r09_compound_adversarial, adm 4)` bit-for-bit (`groups`, all 24 `float64` traces, all 24 peak arrays).
  15. `resource_and_budget` (4 checks): Main worker `<= 480s`, fresh worker `<= 120s`, total `<= 600s`, combined peak RSS `<= 3072 MiB`.

---

## 3. Native Harbor 0.28.0 Oracle & Nop Baseline Table

### Pooled Oracle Metrics & Headroom (`reward = 1.0`, `87/87` PASS)

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Worst Regime | Regime Limit | Min Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Trace | `0.034645` | `0.0480` | `27.82%` | `0.0456` (`r07`) | `0.0604` | `24.51%` |
| Slope | `0.049953` | `0.0705` | `29.14%` | `0.0600` (`r09`) | `0.0810` | `25.98%` |
| Timing | `0.067638` | `0.0945` | `28.43%` | `0.0791` (`r09`) | `0.1055` | `25.05%` |
| Contour | `0.004962` | `0.00645` | `23.07%` | `0.00564` (`r08`) | `0.0071` | `20.54%` |
| Overlay | `0.086002` | `0.1150` | `25.22%` | `0.0915` (`r03`) | `0.1290` | `29.10%` |

### Per-Regime Oracle Breakdown

| Regime | Trace (`<=0.0604`) | Slope (`<=0.0810`) | Timing (`<=0.1055`) | Contour (`<=0.0071`) | Overlay (`<=0.1290`) |
|---|---:|---:|---:|---:|---:|
| `r00_balanced_clinical` | `0.0300` | `0.0449` | `0.0627` | `0.00469` | `0.0850` |
| `r01_harmonic_collision` | `0.0350` | `0.0510` | `0.0744` | `0.00561` | `0.0865` |
| `r02_quadratic_cross_axis` | `0.0316` | `0.0479` | `0.0676` | `0.00466` | `0.0833` |
| `r03_wide_asymmetric_delays` | `0.0267` | `0.0419` | `0.0564` | `0.00419` | `0.0915` |
| `r04_sign_reversing_gains` | `0.0324` | `0.0474` | `0.0625` | `0.00487` | `0.0832` |
| `r05_motion_transients` | `0.0333` | `0.0486` | `0.0692` | `0.00479` | `0.0867` |
| `r06_overlapping_dropouts` | `0.0374` | `0.0540` | `0.0729` | `0.00485` | `0.0894` |
| `r07_tachycardia_surge` | `0.0456` | `0.0549` | `0.0609` | `0.00469` | `0.0831` |
| `r08_bradycardia_reflection` | `0.0300` | `0.0490` | `0.0707` | `0.00564` | `0.0850` |
| `r09_compound_adversarial` | `0.0444` | `0.0600` | `0.0791` | `0.00563` | `0.0864` |

- **Timing & Memory**: `main_worker = 53.987s`, `fresh_worker = 2.062s`, `total_verify = 56.482s`, `peak_combined_rss = 284.78 MiB`.
- **Harbor `nop`**: `reward = 0.0` (`3/4` pass, `1` fail on `NotImplementedError`, `0` exceptions, `23s` total).

---

## 4. Independent Wrong-Control Discrimination Matrix (7 Controls, 7/7 Failed `0.0`)

Private control scripts and results are archived under `authoring/bme-213-nature-a-universal-log-for-medical/b-controls-r2/`.

| Control | Strategy | Checks (Pass/Total) | Reward | Failure Summary |
|---|---|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | `3/4` | `0.0` | Raises `NotImplementedError` on `link` (caught cleanly) |
| `ctrl2b_tamper_replay` | Modified `replay.py` transport | `2/3` | `0.0` | Caught immediately by SHA-256 anti-tamper check |
| `ctrl2_motion_blind_bypass` | Exact `link`, ignores motion refs (linear NaN fill + `bandpass` + `find_peaks`) | `32/87` | `0.0` | Fails all `55/55` SLA checks (`Trace=1.138, Slope=1.452, Timing=5.595, Contour=0.1994, Overlay=0.5758`) |
| `ctrl3_decoupled_static_linear` | Exact `link`, static zero-lag linear OLS on `[m1, m2]` + baseline | `32/87` | `0.0` | Fails all `55/55` SLA checks (`Trace=1.130, Slope=1.490, Timing=5.531, Contour=0.2034, Overlay=0.5668`) |
| `ctrl4a_strong_static_volterra_fir` | Exact `link`, full 55-tap static Volterra FIR (lags `0..10`, all 5 nonlinear channels) + cubic spline | `4/5` | `0.0` | Fails Admission 0 validity (uncancelled time-varying motion breaks peak spacing `min=400 > 200`) |
| `ctrl4c_strong_zerolag_whitened_tv` | Exact `link`, 3-iter Spectral-Whitened GLS with 7-spline time-varying quadratic gains, zero-lag | `4/5` | `0.0` | Fails Admission 0 validity (uncancelled delayed motion breaks peak spacing `max=1769 > 200`) |
| `ctrl4d_strong_1pass_curvature` | **Strong competent baseline**: exact `link`, curvature pre-whitening, coordinate-descent delay search `0..10`, Legendre-5 time-varying gains on all 5 linear+quadratic+cross-axis channels, linear gap fill, `bandpass`, `find_peaks` (no iterative pulse-protected refit / periodic gap inpainting) | `70/87` | `0.0` | Fails `17` SLA checks across **5 distinct families** (`pooled_sla`, `r01`, `r06`, `r07`, `r09`) and **4/5 pooled axes** (`Trace=0.0617/0.048`, `Slope=0.0832/0.0705`, `Timing=0.1027/0.0945`, `Contour=0.00675/0.00645`) |

All Docker verification images were cleaned up (`docker rmi -f bmebench-b-bme-213-nature-a-universal-log-for-medical:verify`) with zero orphan containers remaining.
