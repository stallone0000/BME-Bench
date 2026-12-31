# Role B Blind Independent Grader & Verification Report

**Task ID:** `bme-290-iclr-benchmarking-ecg-fms-a-realit` (`T01_BSP` / `neuro-signal`)  
**Verdict:** `needs_a_repair` (2 concrete, contract-violating bugs in `solution/vector.inc` caught by blind independent hidden verifier; all `environment/` / `CONTRACT.md` / anonymity / authenticity checks PASS)

---

## 1. Step 0 Pre-Check (Strictly Blind to `solution/`)

- **Day-1 Anonymity & Zero Provenance Leaks:** PASS. Full scan of `instruction.md`, `task.toml`, and `environment/**` confirmed zero paper title/author/venue/DOI/arXiv/GitHub URLs, zero local usernames/hostnames/internal paths/mirror references, and SHA-256 parity with `PUBLIC-HANDOFF.md`.
- **Docker & Runtime Hygiene:** PASS. `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity:** PASS. The task is genuinely embedded in the upstream `clinical_ts` codebase (`VectorTransform.estimate`, `TimeSeriesDataset.reconstruct`, `S4Model`/`S42`/`LearnableQueryAttentionPool1d`, `FixedCrop`, `TimeSeriesDataset.aggregate_predictions`) and requires coupled 12-lead equivalent cardiac dipole (`field` obeying exact Einthoven/Goldberger identities) and sub-Hz baseline displacement recovery under realistic acquisition faults and morphological shifts.
- **`CONTRACT.md` Clarity:** PASS. Signal conventions, read-only array semantics, timing masks (`[-7,+7]`, `[+8,+40]`), hard limits (`max|diff(B)| <= 0.0345 mV/sample`, `median|leads - X - B@field.T| <= 0.063 mV`, `|x| <= 8 mV`), batching (16 interleaved clean/restored pairs in float32 promoted to float64), and 10 pooled/worst-regime acceptance ceilings are unambiguous.

---

## 2. Independent Blind Hidden Verifier Architecture (`tasks/.../tests/`)

Designed and frozen strictly from `CONTRACT.md` before reading `solution/`:

- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/test.sh): Sets 2-thread env vars, creates `/logs/verifier`, traps cleanup on `EXIT`, runs `/tests/verifier.py`, and guarantees valid `reward.txt` and `results.json` even on candidate crash.
- [manifest.json](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/manifest.json): Exact SHA-256 digests of the 6 fixed files (`pipeline.py`, `probe.py`, `parameters.json`, `s4_model.py`, `s42.py`, `heads.py`) and exact preserved byte prefixes of `time_series_dataset.py` (1735 B) and `time_series_dataset_transforms.py` (2040 B).
- [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/worker.py): Persistent isolated subprocess staged in a temporary directory containing **only** the verified fixed files and the agent's two edited modules. Receives `(leads, field, triggers)` over a Unix domain socket (ground truth `(C, D, Y)` never enters the worker process or disk), enforces `pipeline.restore` invocation of `VectorTransform.estimate` and `TimeSeriesDataset.reconstruct` on fresh objects, blocks subprocesses, checks zero candidate stdout, checks zero argument mutation, and tracks `ru_maxrss` and `torch.get_num_threads()`.
- [verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/verifier.py): Stages a separate clean copy of `probe.py` + verified original prefixes (never importing candidate code) for downstream S4 inference, runs 16 evaluation families (101 mandatory checks total), and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- [phantom.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/phantom.py): Deterministic independent synthetic 12-lead ECG generator (`master_seed=20261231`) across 12 hidden regimes × 96 records = 1,152 records:
  1. `R01_sinus_baseline_drift` — Sinus arrhythmia with strong multi-component sub-Hz wander & DC offset
  2. `R02_st_elevation_plateau` — Sustained ST elevation/depression vector plateaus + DC offset
  3. `R03_broad_discordant_ectopic` — Intermittent wide, rotated ectopic complexes with discordant T waves & compensatory pauses
  4. `R04_t_wave_alternans` — Beat-to-beat unequal/alternating T-wave amplitudes & axes
  5. `R05_tachycardia_overlap` — Fast adult tachycardia with T-P tail overlap
  6. `R06_bradycardia_edge_beats` — Slow/irregular/AF-like rhythms with partial beats near record boundaries (`r < 9` or `r > 985`)
  7. `R07_muscle_tremor_bursts` — Heavy lead-specific and dipole-coherent 15–44 Hz EMG tremor bursts
  8. `R08_line_interference_coherent` — Coherent and lead-specific 40 Hz (aliased 60 Hz) & 49.6 Hz line interference
  9. `R09_electrode_transients` — Step-exponential electrode pops & contact spikes overlapping beats
  10. `R10_rank_deficient_precordial_drop` — Extended 5–6 precordial or 6 limb simultaneous dropouts (rank-deficient lead subsets)
  11. `R11_simultaneous_multi_lead_gaps` — Short 10–12 lead simultaneous blackouts overlapping QRS complexes & T waves
  12. `R12_combined_multifault_stress` — Compound morphology + baseline + EMG + line + transients + rank-deficient & simultaneous multi-lead gaps

---

## 3. Discrimination Matrix: 4 Wrong Controls vs Unmodified Oracle vs Patched Oracle

All controls were executed through `/tests/test.sh` against the exact frozen 1,152-record verifier (`tasks/.../tests/`). Wrong-control scripts are stored privately in `authoring/.../b-controls/`.

| Candidate | Reward | Checks Passed | Runtime | Combined RSS | Failure Mode |
| --- | ---: | ---: | ---: | ---: | --- |
| **C1: `nop`** (untouched workspace) | **0.0** | 9 / 10 | 19 s (Harbor) | — | `NotImplementedError` on first record |
| **C2: `standalone-bypass`** (modified `pipeline.py`) | **0.0** | 7 / 8 | < 2 s | — | Caught immediately by SHA-256 integrity check on `pipeline.py` |
| **C3: `decoupled-naive`** (ridge LS + moving median + linear interp) | **0.0** | 31 / 101 | 45.6 s | 1250 MiB | Fails **all 10/10** pooled & worst-regime acceptance SLAs |
| **C4: `strong-competent-baseline`** (Huber-IRLS + TP/PR spline + 40 Hz notch + phase-adaptive Butterworth LP) | **0.0** | 70 / 101 | 132.4 s | 1251 MiB | Fails **31 checks** including **9/10** acceptance SLAs across all 5 loss axes |
| **Harbor `oracle` (unmodified `solution/`)** | **0.0** | 98 / 101 | 37.4 s (54 s Harbor) | 1250 MiB | Fails `R11` gap (`0.0509 > 0.0180`), `R12` gap (`0.0309 > 0.0180`), `worst_regime_gap` |
| **Patched Oracle** (in-container 5-line fix to `solution/vector.inc` only) | **1.0** | **101 / 101** | 34.5 s | 1250 MiB | Passes all 101 checks with **32.8%–51.3% headroom** on all 10 SLAs |

### Exact Quantitative Comparison Table (All 10 `CONTRACT.md` Limits)

| Loss Axis | `CONTRACT.md` Ceiling | C3 Naive | C4 Strong Classical | Harbor `oracle` (Current) | Patched Oracle (5-line fix) | Patched Headroom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Displacement — Pooled** (mV) | `0.0096` | 0.0313 (FAIL) | 0.0097 (FAIL) | 0.0052 (PASS) | 0.0051 (PASS) | **47.3%** |
| **Complex — Pooled** (mV) | `0.0205` | 0.0461 (FAIL) | 0.0264 (FAIL) | 0.0120 (PASS) | 0.0100 (PASS) | **51.3%** |
| **Repolarization — Pooled** (mV) | `0.0163` | 0.0428 (FAIL) | 0.0159 (PASS) | 0.0084 (PASS) | 0.0082 (PASS) | **50.0%** |
| **Gap — Pooled** (mV) | `0.0140` | 0.0470 (FAIL) | 0.0264 (FAIL) | 0.0131 (PASS) | 0.0073 (PASS) | **47.5%** |
| **Measurement Drift — Pooled** | `0.0535` | 0.2687 (FAIL) | 0.0917 (FAIL) | 0.0358 (PASS) | 0.0341 (PASS) | **36.4%** |
| **Displacement — Worst** (mV) | `0.0123` | 0.0385 (FAIL) | 0.0162 (FAIL) | 0.0082 (PASS) | 0.0077 (PASS) | **37.3%** |
| **Complex — Worst** (mV) | `0.0250` | 0.0694 (FAIL) | 0.0474 (FAIL) | 0.0231 (PASS) | 0.0126 (PASS) | **49.5%** |
| **Repolarization — Worst** (mV) | `0.0197` | 0.0554 (FAIL) | 0.0220 (FAIL) | 0.0129 (PASS) | 0.0119 (PASS) | **39.4%** |
| **Gap — Worst** (mV) | `0.0180` | 0.0770 (FAIL) | 0.0618 (FAIL) | **0.0509 (FAIL)** | 0.0098 (PASS) | **45.7%** |
| **Measurement Drift — Worst** | `0.0760` | 0.3538 (FAIL) | 0.1087 (FAIL) | 0.0512 (PASS) | 0.0510 (PASS) | **32.8%** |

Hard limits on Harbor `oracle`: `max|diff(B)| = 0.01662 <= 0.0345`, `max median|residual| = 0.04594 <= 0.063`, `0` Harbor exceptions (`verifier.timeout_sec = 600 >= 16×` oracle verify time `37.4 s`).

---

## 4. Defects Requiring Role A Repair (`needs_a_repair`)

Both defects reside in [solution/vector.inc](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/solution/vector.inc) and directly violate explicit promises in [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/CONTRACT.md):

### Defect 1 (Fatal — Causes Harbor `oracle` Reward `0.0` on `R11` and `R12`): Simultaneous Multi-Lead Gaps Overlapping Trigger `r`
- **Contract specification:** `CONTRACT.md` explicitly states *"NaN means unavailable, including simultaneous gaps"*, *"Individual observed subsets may be ill-conditioned or rank deficient"*, and *"Missingness can overlap transients or complexes."*
- **Root cause in `solution/vector.inc`:**
  1. Lines 29–30 compute `vec = raw[r] - raw[r-9]` and `out = np.linalg.norm(vec - np.median(vec, axis=0), axis=1) > .54` without checking whether `r` (or `r-9`) is actually observed and well-conditioned. When a simultaneous 10–12 lead gap covers trigger `r`, `raw[r]` collapses toward `[0, 0, 0]`, causing `out = True` to misclassify the normal sinus beat as an ectopic outlier and isolate it from the shared normal-beat GP basis.
  2. Lines 61–64 set `info = np.maximum(np.linalg.eigvalsh(normal)[:, 0], .002)` and `var = sd**2 * (1 + .08*(~valid).sum(1) + .34/info)` plus `var[info < .13] += (.13 - info)**2 * 3`. Even when `valid.sum(1) == 0` (all 12 leads missing), `var` caps at `~0.16 mV²` (comparable to QRS variance `0.21 mV²`), so the GP treats `raw[t] = 0` as an informative zero-voltage measurement and pulls reconstructed QRS peaks down by `0.4–0.96 mV`.
- **Reproducible counterexamples (from `phantom.py`, `master_seed=20261231`):**
  - `R11_simultaneous_multi_lead_gaps` record `0`: simultaneous 12-lead gap overlapping trigger near `t=255` (`n_obs=0`, `dist_to_r=1`) causes `0.508 mV` peak error; regime mean `gap = 0.050914 mV > 0.0180 mV` ceiling (`2.83×` over limit).
  - `R12_combined_multifault_stress` record `0`: simultaneous 12-lead gap overlapping trigger at `t=280` (`n_obs=0`, `dist_to_r=0`) causes `0.877 mV` peak error; regime mean `gap = 0.030940 mV > 0.0180 mV` ceiling (`1.72×` over limit).

### Defect 2 (Boundary Wrap-Around Bug — Violates `CONTRACT.md` "no wrapping"): Negative Index `raw[r - 9]` for Left-Edge Triggers (`r < 9`)
- **Contract specification:** `CONTRACT.md` explicitly states *"There is no wrapping, pre-roll, delayed lead or sample outside the record"* and *"Events near the ends may have only part of their waveform present."*
- **Root cause in `solution/vector.inc`:** Line 29 evaluates `raw[r - 9]` with no lower bound. Whenever a trigger occurs at `0 <= r < 9` (as in `R06_bradycardia_edge_beats`), Python negative indexing wraps `r - 9` to the end of the 10-second record (`991..999`), subtracting the end-of-record baseline from the start-of-record QRS and falsely flagging the edge beat as ectopic.

### Verified Minimal Fix for Role A
Guarding beat outlier classification on observed, well-conditioned triggers with clamped `r - 9` and assigning high observation variance when `< 3` leads are observed (`valid.sum(1) < 3`) resolves both defects cleanly in one pass:
- `R11_simultaneous_multi_lead_gaps` gap drops from `0.0509 -> 0.0086 mV` (`52%` headroom).
- `R12_combined_multifault_stress` gap drops from `0.0309 -> 0.0096 mV` (`47%` headroom).
- Overall Harbor `oracle` rises from `98/101 (0.0)` to **`101/101 (1.0)`** with `32.8%–51.3%` headroom across all 10 SLAs, while `C1..C4` all remain `0.0`.
