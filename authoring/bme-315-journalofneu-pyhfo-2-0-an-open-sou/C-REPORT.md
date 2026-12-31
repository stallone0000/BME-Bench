# Role C Independent Quality, Real-Systems & Anonymity Audit — `bme-315-journalofneu-pyhfo-2-0-an-open-sou`

- **Task ID**: `bme-315-journalofneu-pyhfo-2-0-an-open-sou`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Audit Round**: Post-Repair Final Re-Audit
- **Verdict**: **`ready_for_luna`** (0 defects; previous missing `import math` defect in `environment/utils_feature.py` fully resolved and re-verified)
- **Audit Score**: **95 / 100**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — **PASS**
- **Paper grounding**:
  - `seed_spec.json`: `pub_year = 2025` (Journal of Neural Engineering, DOI `10.1088/1741-2552/ae10e0`, medRxiv May 11, 2025 full text).
  - `paper.txt` exists (`52,561` bytes `>= 14,000` chars; confirmed authentic PyHFO 2.0 full text).
  - `paper.pdf` exists (valid PDF 1.5, 33 pages).
  - `PROVENANCE.md` maps concrete paper sections, figures, and tables (`§§2.1, 2.5, 3.1–3.6, 3.8–3.10`, Figs 1–5, 7, Tables 1–2) directly to upstream repo files (`src/hfo_app.py`, `src/utils/utils_filter.py`, `src/utils/utils_detector.py`, `src/classifer.py`, `src/hfo_feature.py`, `src/utils/utils_feature.py`) and records the `utils_feature.py` repair verification.
- **Upstream repository & critical-path integration**:
  - `upstream-repo/` exists with verified `HEAD` SHA `15dcd158ae9e74a17a2a7668055293d4979d1df0` matching `seed_spec.json` (`git rev-parse HEAD`).
  - Substantive upstream source code is integrated directly on the critical execution path:
    - `environment/utils_filter.py`: upstream two-pass Chebyshev II SOS filter (`construct_filter`, `filter_data`), byte-locked and invoked on every batch by `frontend.acquire`.
    - `environment/utils_detector.py`: upstream `LocalThresholdDetectorMixin` and `HFOThresholdDetector` (7,482-byte locked prefix), invoked on every candidate by `frontend.acquire` and extended in place via `HFOThresholdDetector.resolve(self, raw, band)`.
    - `environment/utils_feature.py`: upstream NumPy `compute_spectrum` helper (1,686-byte locked prefix), now properly restoring `import math` from `upstream-repo/src/utils/utils_feature.py` line 2. Both `environment/smoke.py` and `tests/verify_integration.py` explicitly execute `utils_feature.compute_spectrum(..., ps_FreqSeg=8)` at runtime and assert shape `(8, 512)` and finiteness.
  - Role B's `ctrl2_bypass` (modifying `pipeline.py` to bypass `resolve`) fails with `reward = 0.0` (3/19 checks pass).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**
- **Agent-visible & task files (`tasks/bme-315-journalofneu-pyhfo-2-0-an-open-sou/**`)**:
  - Word-boundary and substring case-insensitive scans confirmed **zero** leaks of paper title, author names, venue, cohorts (`UCLA`, `Zurich`), DOIs, arXiv/bioRxiv/medRxiv IDs, GitHub/GitLab URLs, commit SHA, or repository names (`pyhfo`).
  - **Zero** leaks of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml`**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, no `[verifier.environment]`.
- **`PUBLIC-HANDOFF.md`**: All 10 public file SHA-256 hashes and the 1,686-byte `utils_feature.py` prefix SHA-256 (`d949a7a7...`) match disk byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Runtime Hygiene — **PASS**
- **Authentic BME computation**: Genuine intracranial EEG depth-contact HFO analysis grounded in the upstream neuro-signal codebase: 2 kHz two-pass Chebyshev II SOS bandpass front-end (`80–500 Hz`), robust moving-RMS trigger alignment, 3-contact depth-dipole spatial unmixing, chirped Gaussian oscillatory packet estimation (`100–450 Hz`, `8–22 ms`), 6 neurophysiological/hardware artifact confounders (widespread bursts, focal spike ringing, contact pops, decaying contact ringing, localized broadband bursts, modulated line harmonics), focal biphasic spike co-occurrence estimation, `[L, R)` support recovery, and full-clip signed oscillatory waveform `v(t)` reconstruction. Not a stdin/stdout JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Dockerfile & runtime**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64` (`linux/arm64`), keeps default root user (`User=`), sets 2-thread BLAS/OMP/MKL/Torch env vars + `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically (`max_diff = 0.00e+00`) at `332.8 MiB` peak RSS (`<= 3072 MiB` / 3 GiB).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — **PASS**
- **Anti-shortcut & non-leakage**: Not self-fuzzable and not a convex KKT certificate problem; `CONTRACT.md` states physical signal conventions, editable regions, output schema, metric formulas, and exact ceilings without leaking closed-form solver recipes.
- **Oracle solution integrity**: `solution/solve.sh`, `solution/resolve.inc`, and `solution/review.inc` perform genuine signal processing (flank line-harmonic cancellation, analytic chirp search + 7-step variable-projection refinement, spatial common-mode subtraction, backward damped-resonance discrimination, whitened multiscale spike matching), preserve exact prefix SHA-256 hashes on both editable files, and have zero `/tests/` access.
- **Fairness & headroom**: All 77 metric comparisons (5 pooled + 12×6 per-regime) pass with `>= 16.25%` headroom (`>= 15%` required). Tightest margin across the entire suite is `std_03_spike_rich_zone.spike_score = 0.2906 <= 0.347` (`+16.25%`); pooled margins range from `+22.7%` to `+55.7%`.
- **Wrong-control discrimination (`b-controls/*_logs/results.json`, all re-run post-repair at 19:57–19:58)**:
  - `ctrl1_nop`: `reward = 0.0` (`4/19` pass)
  - `ctrl2_bypass`: `reward = 0.0` (`3/19` pass)
  - `ctrl3_decoupled` (single-channel Hilbert + bandpass): `reward = 0.0` (`6/19` pass; fails all 12 regimes + pooled)
  - `ctrl4_strong_baseline` (multi-channel per-clip ch2-OLS + FFT notch + Hilbert Gaussian + dipole/symmetry/impulse + focal spike): `reward = 0.0` (`6/19` pass; fails all 12 regimes + pooled on Art `0.5799 > 0.199`, Bnd `0.2330 > 0.154`, Src `0.4250 > 0.288`, BER `0.2240`)
  - `ctrl5_tuned_baseline` (batch-adaptive ch2-OLS + batch comb notch + dipole-enhanced Hilbert + calibrated multi-feature logistic): `reward = 0.0` (`6/19` pass; fails all 12 regimes + pooled on Art `0.4493 > 0.199`, Src `0.3116 > 0.288`, BER `0.1606`)

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check — **PASS**
- **Harbor `oracle` receipt** (`bme-315-journalofneu-pyhfo-2-0-a__LrbWesG`, finished `2026-12-31T11:59:05Z`, strictly after all task edits):
  - `verifier/reward.txt == 1.0`, `result.json` `exception_info == null`, `task_checksum == 789c3c4319a4bd93190be27230c53a95c39e100ccee2fc7dd7fa553ed22242dc`.
  - `verifier/results.json`: `19/19` checks passed across all 8 families (6 integration/contract checks, 12 hidden regimes totaling 8,640 clips, pooled aggregate SLA), `total_elapsed_sec = 32.014 s` (`18.7x` headroom under `600 s`), max per-batch `1.789 s <= 90 s`, peak RSS `332.8 MiB <= 3072 MiB`.
- **Harbor `nop` receipt** (`bme-315-journalofneu-pyhfo-2-0-a__Vmxgpow`, finished `2026-12-31T12:00:21Z`):
  - `verifier/reward.txt == 0.0`, `result.json` `exception_info == null`, identical `task_checksum`.
  - `verifier/results.json`: `4/19` checks passed (`15` failed: editable-prefix/unchanged check, input sensitivity, all 12 regimes, pooled SLA), `total_elapsed_sec = 42.295 s`.
- **Ground-truth spot-checks (`tests/` vs `CONTRACT.md`)**:
  1. **Repair & prefix hash pinning**: `tests/verify_integration.py` `IMMUTABLE_SHA256` and `EDITABLE_SPECS` match `environment/{utils_filter,frontend,pipeline,utils_detector,utils_feature}.py` byte-for-byte, and `probe_script` explicitly validates `utils_feature.compute_spectrum(raw1[0, 0], ps_FreqSeg=8)` on read-only input.
  2. **Target interval `[L, R)` & ties-to-even rounding**: `tests/synth_regimes.py:864-869` computes `int(np.rint(c_clip -/+ 2.0 * sig_all[i]))` (IEEE ties-to-even) and asserts `|c_clip - 256| <= 125`, `0 <= L < R <= 512`, `20 <= R - L <= 300`, matching `CONTRACT.md` verbatim.
  3. **Unrounded float64 metrics & ceilings**: `tests/evaluate.py:26-96, 253-257, 297-302` matches every formula (`miss_score`, `artifact_score`, `spike_score`, `boundary` capped at `1.0`, `source` capped at `1.5`, `ber = 0.5*(miss_rate + fp_rate)`) and every ceiling in `CONTRACT.md`'s table using unrounded `metrics[k] > lim`.

---

## 6. Final Verdict
Approved **`ready_for_luna`** (`score = 95`, `0` defects). All authenticity, provenance, anonymity, fairness, anti-shortcut, wrong-control discrimination, and native Harbor 0.28.0 verification gates pass cleanly.
