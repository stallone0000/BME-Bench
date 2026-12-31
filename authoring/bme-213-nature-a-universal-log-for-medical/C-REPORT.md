# Role C Independent Quality, Real-BME-Systems Authenticity & Anonymity Audit

- **Task ID**: `bme-213-nature-a-universal-log-for-medical` (`T11_BHI`, `neuro-signal`)
- **Decision**: `ready_for_luna`
- **Audit Score**: `95 / 100`
- **Harbor 0.28.0 Verified Receipts**: `oracle = 1.0` (`87/87` PASS, `exception_info = null`), `nop = 0.0` (`3/4` PASS, `exception_info = null`)
- **Real-Systems Verified**: `true`
- **Anonymity Clean**: `true`
- **Blocking Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2026` (within `2025–2026`), `venue = Nature`, `doi = 10.1038/s41586-026-11510-7`, `repo_url = https://github.com/mims-harvard/medlog`, `head_sha = afc13a078da5ed439955b6862399c12306e9566d`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-213-nature-a-universal-log-for-medical/paper.pdf`: Valid PDF 1.7, `61` pages, `35.86 MiB`.
  - `authoring/bme-213-nature-a-universal-log-for-medical/paper.txt`: `177,581` characters (`>= 14,000` requirement). Spot-checked Methods §2 (lines `1931–2003`) directly confirming the wearable PPG tetanus severity alert pilot, 3rd-order `0.5–8 Hz` zero-phase Butterworth filtering, `0.33 s` / `0.4 SD` peak detection, 4 alert strata around Ablett Grade 4 transition (`±6 h`, `>= 5 min` stable baseline), 30 s / 80-sample median beat synthesis, correlation-distance medoid window selection, and central-beat overlay analysis.
- **Official Upstream Repo & Critical-Path Integration**:
  - `authoring/bme-213-nature-a-universal-log-for-medical/upstream-repo/` exists as a clean checkout at exact `HEAD = afc13a078da5ed439955b6862399c12306e9566d`.
  - `PROVENANCE.md` accurately maps paper sections/Methods §2 lines to `src/vietnam/prepare.py`, `src/vietnam/waveforms.py` (lines `105–109`, `163–210`, `293–349`), and `src/vietnam/beat_overlay.py` (lines `47–86`).
  - Substantive upstream code is retained directly on the critical execution and grading path: `environment/waveforms.py` retains upstream `bandpass`; `environment/audit.py` retains verbatim upstream `confirmed_alerts`, `ablett4_transition`, `dismissed_alerts`, `false_positive_alerts`, and adapts `window_median_beat`, `medoid_window`, and `middle_beat` in `Archive`. Both `environment/replay.py` and `environment/audit.py` are SHA-256 verified at grading time, and `tests/grade.py` imports `audit.py` directly for ground-truth stratification and medoid/contour scoring. Bypass/tamper controls (`ctrl1_nop`, `ctrl2b_tamper_replay`, `ctrl2_motion_blind_bypass`, and Role A's `standalone_bypass`) all fail `0.0`.

---

## 2. Day-1 Anonymity & Hygiene Check (PASS)

- **Agent-Visible Surface (`instruction.md`, `environment/**`, `task.toml`)**:
  - Verified all 9 SHA-256 hashes in `PUBLIC-HANDOFF.md` match byte-for-byte.
  - Automated regex scan and manual inspection confirmed **zero** paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, GitHub/GitLab URLs, clinical site names (`Vietnam`, `SmartCare`, `Bangkok`, `tetanus`), or lab names in any agent-visible file.
  - Note: Package-level `tasks/bme-213-nature-a-universal-log-for-medical/NOTICE` preserves the upstream MIT copyright notice (`Copyright (c) 2025 Zitnik Lab`) outside the Docker build context (`environment/Dockerfile` only copies `environment/` to `/workspace`) and outside the agent-visible surface.
- **Infrastructure Hygiene (`tasks/bme-213-nature-a-universal-log-for-medical/**`)**:
  - Automated scan confirmed **zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Compliance**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]`, `verifier.timeout_sec = 600.0` (`10.6x` oracle verify time), `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.

---

## 3. Real-BME-Systems Authenticity & Container Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Combines retrospective clinical event-revision linkage and Ablett-score severity alert stratification (`audit.strata`) with nonlinear, multi-delay (`0–100 ms`), time-varying optical PPG contact-motion artifact cancellation (linear + quadratic + cross-axis coupling, sign-reversing smooth gains, motion transients, overlapping dropout inpainting) and systolic fiducial/medoid/central-beat morphology extraction (`Archive`). Genuine physiological signal processing and retrospective clinical audit — neither a trivial JSONL puzzle nor a black-box ML `.fit()` wrapper.
- **Container & Runtime Compliance (`environment/Dockerfile`, `tests/test.sh`)**:
  - Uses authorized ARM64 image `bmebench-base-neuro-signal:arm64` with default root user and 2-thread BLAS/OMP/MKL/Torch caps.
  - 100% offline and deterministic (bit-for-bit fresh-worker replay verified on `r09_compound_adversarial` admission 4).
  - Peak combined RSS is `284.78 MiB` (`9.3%` of the `3072 MiB` budget).
  - No leftover Docker containers or verification images remain on the host.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **No Recipe Leakage & No Oracle Cheating**:
  - `environment/CONTRACT.md` specifies the physical forward model, reference filter/peak definitions, archive operations, and scoring formulas without leaking closed-form estimation recipes (curvature pre-whitening, Legendre-5 time-varying basis, coordinate-descent delay search, 7-harmonic complex demodulation, pulse-protected refitting, periodic gap inpainting).
  - `solution/solve.sh` simply copies `solution/{beat_overlay,waveforms}.py` into `/workspace`. `solution/waveforms.py` and `solution/beat_overlay.py` are clean, self-contained mathematical implementations that never touch `/tests/`, external state, or event IDs.
- **100% Contract Fairness & Headroom**:
  - Every tested invariant, unit (`100 Hz`, integer UTC seconds, `I = [150, 2850)`), boundary condition, metric formula, and pooling hierarchy in `tests/grade.py` matches `CONTRACT.md` verbatim.
  - Oracle headroom is squarely in the fair `>= 15%` range across every continuous axis:
    - Pooled headrooms: Trace `27.82%`, Slope `29.14%`, Timing `28.43%`, Contour `23.07%`, Overlay `25.22%`.
    - Worst-regime headrooms: Trace `24.51%` (`r07`), Slope `25.98%` (`r09`), Timing `25.05%` (`r09`), Contour `20.54%` (`r08`), Overlay `29.10%` (`r03`).
- **Wrong-Control & Strong Baseline Discrimination (`b-controls-r2/results/summary.json`)**:
  - All `7/7` controls fail with `reward = 0.0`: `ctrl1_nop`, `ctrl2b_tamper_replay`, `ctrl2_motion_blind_bypass` (`32/87`), `ctrl3_decoupled_static_linear` (`32/87`), `ctrl4a_strong_static_volterra_fir` (`4/5`), `ctrl4c_strong_zerolag_whitened_tv` (`4/5`), and `ctrl4d_strong_1pass_curvature` (`70/87`).
  - Notably, `ctrl4d_strong_1pass_curvature` is a genuinely competent baseline (exact `link`, curvature pre-whitening, coordinate-descent delay search `0..10`, Legendre-5 time-varying gains on all 5 linear+quadratic+cross-axis channels, linear gap fill, `bandpass`, `find_peaks`) and still fails `17/87` checks across **5 distinct families** (`r01_harmonic_collision`, `r06_overlapping_dropouts`, `r07_tachycardia_surge`, `r09_compound_adversarial`, and `pooled_sla`, failing `4/5` pooled metrics).

---

## 5. Verification of Role B's Native Harbor 0.28.0 Receipts (PASS)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `14:15:57` and `14:16:29`, strictly after final `tests/grade.py` edit at `14:14:18`):

| Run | Trial Directory | `reward.txt` | `exception_info` | `reward_valid` | `verifier/results.json` | Elapsed / RSS |
|---|---|---:|---|---|---|---|
| **Oracle** | `bme-213-nature-a-universal-log-f__fZvZFXr` | `1.0` | `null` | `true` | `87/87` PASS across all 15 families (`0` fail) | `56.482s` (`main=53.987s`, `fresh=2.062s`) / `284.78 MiB` |
| **Nop** | `bme-213-nature-a-universal-log-f__aQ4t7iZ` | `0.0` | `null` | `true` | `3/4` PASS (`1` fail: `NotImplementedError` on `link`) | `1.204s` / `129.82 MiB` |

---

## 6. Direct Ground-Truth Spot-Check (`tests/grade.py` vs `environment/CONTRACT.md`)

1. **Clinical Linkage Boundary Torture (`gen_admission_ledger` vs `CONTRACT.md` § Clinical linkage & `audit.py`)**:
   - Verified exact boundary tests: Group 2 `[T-21600, T)` (`-21600` included, `T` excluded), Group 3 `|t - T| > 21600` (`±21601` included, `+21600` excluded, `None`/`Change Ablett score`/case-insensitive `noise` excluded), Group 4 stable grade 3 `>= 300s` from every alert including excluded alerts (`±299s` excluded, `±300s` included), superseded revisions, exact duplicate revisions, non-null junk in opposite-field columns, and arbitrary shuffled negative/gapped DataFrame indices. Ground truth is cross-checked directly via `audit_mod.strata(auth_df)`.
2. **Forward Optical & Motion Model (`gen_clean_window`, `gen_motion_refs`, `gen_gap_mask`, `gen_scored_recording` vs `CONTRACT.md` § Optical recording)**:
   - Verified `FS = 100`, `N = 3000`, instantaneous HR clipped to `[68.5, 165.0] ⊂ [68, 166]` bpm, motion references standardized with population std (`ddof=0`), 5 nonlinear channels `[m1, m2, m1^2, m2^2, m1*m2]` with independent delays `0..10` using initial-value hold (`delay_hold`), smooth multi-second signed gains, `<= 10` dropout spans of `<= 12` samples, and target `ref_bandpass` identical to `waveforms.bandpass`.
3. **Scoring & Archive Formulas (`score_admission`, `validate_recording_output` vs `CONTRACT.md` § Landmarks/Binary scoring)**:
   - Verified all 5 loss definitions (Trace, Slope, symmetric clipped Timing `min(10, ...)`, Contour via `audit_mod.Archive.window_median_beat`, and Overlay via `sub_arch.medoid_window` central cycle compared against each clean central cycle in the group), all 10 exact pooled/regime limits, and unrounded `float64` hierarchical averaging (`24 recs -> 9 admissions -> 10 regimes`).

---

## 7. Non-Blocking Observation (`-5 pts`)

- **Minor post-write logging bug on `WorkerError` path (`tests/grade.py` line 1102)**: When a candidate crashes or times out in the main worker (e.g., `nop`), line 1102 passes `{"timing_sec": {"main_worker": ...}}` into `finalize(extra)`, overwriting `payload["timing_sec"]["total"]`. Because `write_outputs(payload, reward)` executes *before* the summary `print(...)` on line 946 and `test.sh` does not set `-e` and exits `0`, `/logs/verifier/reward.txt` (`0.0`), `/logs/verifier/results.json`, and Harbor `exception_info: null` are completely unaffected, but `grade.py` emits a `KeyError: 'total'` traceback to `test-stdout.txt` after writing outputs. Non-blocking for evaluation/Luna.
