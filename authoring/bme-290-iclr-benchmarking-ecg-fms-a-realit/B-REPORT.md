# Role B Blind Independent Grader & Verification Report (Post-Repair Pass)

**Task ID:** `bme-290-iclr-benchmarking-ecg-fms-a-realit` (`T01_BSP` / `neuro-signal`)  
**Verdict:** `ready_for_c` — All Step-0 pre-checks, 101/101 hidden verifier checks on native Harbor `oracle` (`1.0`, `0` exceptions), native Harbor `nop` (`0.0`, `0` exceptions), 5/5 independent wrong controls (`0.0`), and fresh unseen-seed stability checks (`101/101`, `1.0`) PASS with **18.7%–21.9%** headroom across all 10 continuous SLAs.

---

## 1. Step 0 Pre-Check (Strictly Blind to `solution/`)

- **Day-1 Anonymity & Zero Provenance Leaks:** PASS. Full regex and SHA-256 audit of `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title/author/venue/DOI/arXiv/GitHub URLs, zero local usernames/hostnames/internal paths/mirror references, and exact SHA-256 parity with `PUBLIC-HANDOFF.md`.
- **Docker & Runtime Hygiene:** PASS. `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, and pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity:** PASS. Genuine upstream `clinical_ts` integration (`VectorTransform.estimate`, `TimeSeriesDataset.reconstruct`, `S4Model`/`S42`/`LearnableQueryAttentionPool1d`, `FixedCrop`, `TimeSeriesDataset.aggregate_predictions`) recovering coupled 12-lead equivalent cardiac dipole (`field` obeying exact Einthoven/Goldberger identities) and sub-Hz source-space displacement under acquisition faults and morphological shifts.
- **`CONTRACT.md` Clarity & Parity:** PASS. Updated acceptance ceilings in `environment/CONTRACT.md` match `tests/verifier.py` exactly; all signal conventions, read-only input semantics, timing masks (`[-7,+7]`, `[+8,+40]`), hard limits (`|x| <= 8 mV`, `max|diff(B)| <= 0.0345 mV/sample`, `median|leads - X - B@field.T| <= 0.063 mV`), and float32/float64 16-record interleaved probe batching are unambiguous and verified.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/test.sh): Pins 2-thread BLAS/OMP/Torch env vars, creates `/logs/verifier`, cleans up temporary paths via `trap cleanup EXIT`, invokes `/tests/verifier.py`, and guarantees valid `reward.txt` and `results.json` even on candidate crash.
- [manifest.json](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/manifest.json): Exact SHA-256 digests of the 6 fixed files (`pipeline.py`, `probe.py`, `parameters.json`, `s4_model.py`, `s42.py`, `heads.py`) and exact preserved byte prefixes of `time_series_dataset.py` (1735 B) and `time_series_dataset_transforms.py` (2040 B).
- [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/worker.py): Persistent isolated subprocess staged in a temp directory containing **only** verified fixed files + the agent's two edited modules. Receives `(leads, field, triggers)` read-only over Unix socket (ground truth never enters the worker process or disk), enforces `pipeline.restore` invocation of `VectorTransform.estimate` and `TimeSeriesDataset.reconstruct`, blocks subprocesses, checks zero stdout and zero argument mutation, and reports `ru_maxrss` and `torch.get_num_threads()`.
- [verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/verifier.py): Stages a separate clean copy of `probe.py` + untouched data prefixes for downstream S4 inference, runs 16 evaluation families (**101 mandatory checks** total: integrity/anti-bypass, forward/reverse determinism & zero state leakage, 12 hidden regimes × 6 checks each, hard limits & resources, and 10 pooled/worst-regime SLAs), and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- [phantom.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/phantom.py): Deterministic independent synthetic 12-lead ECG generator (`master_seed=20261231`) across 12 hidden regimes × 96 records = **1,152 records**:
  1. `R01_sinus_baseline_drift` — Sinus arrhythmia with strong multi-component sub-Hz wander & DC offset
  2. `R02_st_elevation_plateau` — Sustained ST elevation/depression vector plateaus + DC offset
  3. `R03_broad_discordant_ectopic` — Intermittent wide, rotated ectopic complexes with discordant T waves & compensatory pauses
  4. `R04_t_wave_alternans` — Beat-to-beat unequal/alternating T-wave amplitudes & axes
  5. `R05_tachycardia_overlap` — Fast adult tachycardia with T-P tail overlap
  6. `R06_bradycardia_edge_beats` — Slow/irregular/AF-like rhythms with partial beats near record boundaries (`0 <= r < 9` and `r > 985`)
  7. `R07_muscle_tremor_bursts` — Heavy lead-specific and dipole-coherent 15–44 Hz EMG tremor bursts
  8. `R08_line_interference_coherent` — Coherent and lead-specific 40 Hz (aliased 60 Hz) & 49.6 Hz line interference
  9. `R09_electrode_transients` — Step-exponential electrode pops & contact spikes overlapping beats
  10. `R10_rank_deficient_precordial_drop` — Extended 5–6 precordial or 6 limb simultaneous dropouts (rank-deficient subsets)
  11. `R11_simultaneous_multi_lead_gaps` — Short 10–12 lead simultaneous blackouts overlapping QRS complexes & T waves
  12. `R12_combined_multifault_stress` — Compound morphology + baseline + EMG + line + transients + rank-deficient & simultaneous multi-lead gaps

---

## 3. Discrimination Matrix: 5 Wrong Controls vs Native Harbor `oracle` & Fresh-Seed Oracle

All wrong controls were executed privately via [run_wrong_controls_v2.py](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/b-controls/run_wrong_controls_v2.py) inside Docker (`--cpus=2`, 2 BLAS/OMP/Torch threads) through `/tests/test.sh` against the exact frozen `tasks/.../tests/` suite. Native Harbor `oracle` and `nop` were executed via `harbor run -e docker`.

| Candidate | Reward | Checks Passed | Verify Time | Combined RSS | Failure Mode / Summary |
| --- | ---: | ---: | ---: | ---: | --- |
| **C1: `nop`** (Harbor `nop` + direct control) | **0.0** | 9 / 10 | 18 s (Harbor) | — | `NotImplementedError` on first record (`0` Harbor exceptions) |
| **C2: `standalone-bypass`** (modified `pipeline.py`) | **0.0** | 7 / 8 | < 2 s | — | Caught immediately by SHA-256 digest check on `pipeline.py` |
| **C3: `decoupled-naive`** (ridge LS + moving median + linear interp) | **0.0** | 31 / 101 | 33.2 s | 1250.6 MiB | Fails **70 checks** including **10/10** acceptance SLAs |
| **C4: `strong-competent-baseline`** (Huber-IRLS + TP/PR spline + 40 Hz notch + phase-adaptive LP) | **0.0** | 32 / 101 | 168.6 s | 1250.8 MiB | Fails **69 checks** including **10/10** acceptance SLAs (`1.9×–6.2×` over ceiling) |
| **C5: `beat-template-strong-baseline`** (Cauchy-IRLS + iterative TP/PR spline + ectopic-filtered beat-aligned median template + smoothed residual + lead-space refinement) | **0.0** | 63 / 101 | 22.2 s | 1250.9 MiB | Fails **38 checks** including **10/10** acceptance SLAs (`1.37×–2.46×` over ceiling) |
| **Harbor `oracle` (frozen `master_seed=20261231`)** | **1.0** | **101 / 101** | **31.7 s** (52 s Harbor) | **1250.6 MiB** | Passes all 101 checks, `0` Harbor exceptions, **18.7%–21.9% headroom** |
| **Oracle on fresh unseen seed (`master_seed=20270519`)** | **1.0** | **101 / 101** | **26.8 s** | **1251.2 MiB** | Passes all 101 checks (**17.2%–21.8% headroom**); confirms zero seed overfitting |

---

## 4. Exact Quantitative Table & Oracle Headroom Across All 10 `CONTRACT.md` Limits

| Loss Axis | `CONTRACT.md` Ceiling | C3 Naive | C4 Strong Classical | C5 Beat-Template Strong | Harbor `oracle` (`20261231`) | Oracle Headroom | Fresh Seed (`20270519`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Displacement — Pooled** (mV) | `0.0049` | 0.03130 (FAIL) | 0.00974 (FAIL) | 0.00770 (FAIL) | **0.003884 (PASS)** | **20.7%** | 0.00389 (PASS) |
| **Complex — Pooled** (mV) | `0.0094` | 0.04615 (FAIL) | 0.02644 (FAIL) | 0.01292 (FAIL) | **0.007486 (PASS)** | **20.4%** | 0.00750 (PASS) |
| **Repolarization — Pooled** (mV) | `0.0082` | 0.04279 (FAIL) | 0.01591 (FAIL) | 0.01546 (FAIL) | **0.006493 (PASS)** | **20.8%** | 0.00641 (PASS) |
| **Gap — Pooled** (mV) | `0.0073` | 0.04700 (FAIL) | 0.02641 (FAIL) | 0.01180 (FAIL) | **0.005708 (PASS)** | **21.8%** | 0.00576 (PASS) |
| **Measurement Drift — Pooled** | `0.0340` | 0.26874 (FAIL) | 0.09165 (FAIL) | 0.05785 (FAIL) | **0.026989 (PASS)** | **20.6%** | 0.02705 (PASS) |
| **Displacement — Worst** (mV) | `0.0071` | 0.03846 (FAIL) | 0.01621 (FAIL) | 0.01420 (FAIL) | **0.005586 (PASS)** | **21.3%** | 0.00563 (PASS) |
| **Complex — Worst** (mV) | `0.0122` | 0.06941 (FAIL) | 0.04742 (FAIL) | 0.01910 (FAIL) | **0.009559 (PASS)** | **21.6%** | 0.00958 (PASS) |
| **Repolarization — Worst** (mV) | `0.0126` | 0.05539 (FAIL) | 0.02201 (FAIL) | 0.03094 (FAIL) | **0.010247 (PASS)** | **18.7%** | 0.01000 (PASS) |
| **Gap — Worst** (mV) | `0.0100` | 0.07701 (FAIL) | 0.06178 (FAIL) | 0.01928 (FAIL) | **0.007808 (PASS)** | **21.9%** | 0.00799 (PASS) |
| **Measurement Drift — Worst** | `0.0491` | 0.35383 (FAIL) | 0.10870 (FAIL) | 0.09817 (FAIL) | **0.038758 (PASS)** | **21.1%** | 0.04066 (PASS) |

### Hard Limits, Runtime & Resource Margin (Harbor `oracle`)
- `max|diff(B)| = 0.01664 mV/sample <= 0.0345` (`51.8%` margin)
- `max median|leads - X - B@field.T| = 0.04714 mV <= 0.063` (`25.2%` margin)
- Combined RSS (verifier + isolated worker): `1250.6 MiB < 3072 MiB` (`< 3 GiB`)
- Oracle verify time: `31.703 s` vs `verifier.timeout_sec = 600.0 s` (**18.9×** margin, far exceeding `>= 4×`)
- Both Round-1 defects (`ORACLE_SIMULTANEOUS_GAP_BUG` and `ORACLE_EDGE_WRAP_BUG`) are cleanly resolved in `solution/vector.inc` via exact banded-GP marginalization over observed/identifiable rows and clamped/conditioned outlier checks (`r >= 9`, `reliable[peaks] & reliable[peaks - 9]`).

### Harbor Verification Artifacts
- Oracle job: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-oracle/result.json` (`reward=1.0`, `n_errors=0`)
- NOP job: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-nop/result.json` (`reward=0.0`, `n_errors=0`)
- Wrong-control logs: [wrong_controls_results_v2.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/b-controls/wrong_controls_results_v2.json)
- Temporary verification image `bmebench-b-bme-290-iclr-benchmarking-ecg-fms-a-realit:verify` removed; zero orphaned containers.
