# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-303-ieeejbhi-smartphone-based-detectio`

## Executive Verdict: **`ready_for_luna`** — Score: **96 / 100** (`0` defects)

| Gate | Verdict | Evidence Summary |
|---|---|---|
| 1a. 2025–2026 Full-Text Paper + Official Repo Grounding | **PASS** | `pub_year = 2026` (IEEE JBHI, DOI `10.1109/jbhi.2026.3718492`); `paper.txt` = `77,101` chars (`>= 14,000`); `paper.pdf` = valid PDF 1.7 (`14` pages, matching title); `upstream-repo` exact `HEAD = 76e1f925452da080f1c90e966b17e1617ca0d69c`; `PROVENANCE.md` maps Sections III–V, Eqs. 1–6, Figs. 2–3, Tables I–XI to exact upstream source files; upstream `Recording`, `cut_pad_sample_torchaudio`, `generate_fbank`, and `FrequencyTransfer` (adapted from `SourceToTargetFrequencyMixStyle`) execute on the critical path. |
| 1b. Day-1 Anonymity & Zero Provenance Leaks | **PASS** | Zero matches for authors, title, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, local usernames, hostnames, `/data/shared`, `labdata`, or domestic mirrors across `tasks/bme-303-ieeejbhi-smartphone-based-detectio/`. `task.toml` uses `author_name = "BME-Bench"` and omits `[verifier.environment]`. No task-root `README.md`. |
| 2. Real-BME-Systems Authenticity & Container Hygiene | **PASS** | Authentic dual-microphone smartphone chest auscultation LTV multipath interference cancellation with lung-sound leakage feedback + event-free directional log-mel feature-transfer moment estimation. Uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps root user, 2-thread env caps, 100% offline deterministic, peak RSS `613.6 MiB <= 3072 MiB`. |
| 3. Anti-Shortcut, Fairness & Baseline Discrimination | **PASS** | Non-trivial coupled signal-processing + counterfactual moment-estimation task; `CONTRACT.md` specifies exact physics/metrics without leaking algorithm recipes; `solution/solve.sh` does not read `/tests/`. All 6 pooled metrics achieve `+17.8%` to `+31.5%` oracle headroom on fresh independent seed `20260917`. `5 / 5` wrong controls fail `0.0` (including a strong classical DSP control `ctrl5_very_strong_classical` at `8/86`). |
| 4. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check | **PASS** | `oracle`: `reward = 1.0`, `86/86` checks, `exception_info: null`, `70.10 s` (`8.56×` timeout headroom), `613.6 MiB`. `nop`: `reward = 0.0`, `5/86` checks, `exception_info: null`. All task file timestamps predate both Harbor runs. 5/5 tricky hidden assertions match `CONTRACT.md` identically. |

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

- **Seed metadata (`seed_spec.json`)**:
  - `pub_year`: `2026` (valid in `2025–2026`)
  - Title: *Smartphone-Based Detection of Abnormal Lung Sounds Using Domain-Adaptive Deep Learning* (IEEE JBHI, DOI `10.1109/jbhi.2026.3718492`, arXiv `2612.24084v1`)
  - Upstream repo: `https://github.com/wa976/smartphone-lung-sound-da`, pinned `head_sha`: `76e1f925452da080f1c90e966b17e1617ca0d69c`
- **Artifacts on disk**:
  - `authoring/.../paper.txt`: exists, **`77,101` bytes** (`>= 14,000` threshold).
  - `authoring/.../paper.pdf`: exists, valid **PDF 1.7**, **14 pages**, embedded title matches `seed_spec.json`.
  - `authoring/.../upstream-repo/`: exists, `git rev-parse HEAD` confirmed **`76e1f925452da080f1c90e966b17e1617ca0d69c`** (14 Python files under `deep_learning/`).
  - `authoring/.../PROVENANCE.md`: explicit crosswalk mapping Sections III.A–B, III.C.1–3 (Eqs. 1–3), III.D.1/Fig. 3, III.D.2 (Eqs. 4–6, Table III), IV.A–D (Tables IV–XI), and V.B–E directly to `deep_learning/util/dataset.py`, `deep_learning/util/utils.py`, `deep_learning/models/ast_ftms.py`, `deep_learning/main.py`, and `deep_learning/method/balance_sampler.py`, while clearly documenting benchmark engineering extensions.
- **Substantive upstream source integration on critical path**:
  - `environment/util/dataset.py`: preserves upstream `resample_audio` (`torchaudio.transforms.Resample`) and adapts `butter_lowpass_filter` (manuscript III.D.1 zero-phase 8th-order 1000 Hz SOS at 48 kHz) inside `Recording`.
  - `environment/util/utils.py`: directly retains upstream `cut_pad_sample_torchaudio` and `generate_fbank` (`torchaudio.compliance.kaldi.fbank`, 128 mel bins, 10 ms shift, Hanning window, HTK-compat, dither 0.0).
  - `environment/models/ast_ftms.py`: directly adapts upstream `SourceToTargetFrequencyMixStyle.forward` (block 0 time-axis standardization + affine mix) as `FrequencyTransfer.forward`.
  - `environment/pipeline.py`: executes `Recording.recover` → `Recording.align` → `util.utils.features` → `FrequencyTransfer.estimate` → `FrequencyTransfer.forward`.
  - `tests/verify_bme303.py` verifies SHA-256 of all 6 immutable `/opt/reference` files and 4 fixed `/workspace` files, preserves intact upstream method ASTs/signatures, and requires executable AST modifications in `Recording.recover` and `FrequencyTransfer.estimate`. Role B's `ctrl2_bypass` failed **`0.0`** (`6/86`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- Grep across the entire `tasks/bme-303-ieeejbhi-smartphone-based-detectio/` tree confirmed **zero** occurrences of:
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `huggingface.co`).
- Grep across all agent-visible files (`instruction.md`, `environment/**`, `task.toml`) confirmed **zero** occurrences of:
  - Paper title, authors (`Jeong`, `Nam`, `Jung`, `Kim`), venue (`IEEE`, `JBHI`), DOI (`3718492`, `10.1109`), arXiv/bioRxiv IDs (`2612.24084`), GitHub/GitLab URLs (`wa976`, `smartphone-lung-sound`), or upstream class name (`SourceToTargetFrequencyMixStyle`).
  - Verified that the module name `models/ast_ftms.py` does not appear in `paper.txt` and carries no identifying provenance.
- Confirmed no task-root `README.md` exists.
- Confirmed `task.toml` specifies `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and has no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Domain computation**: Authentic biomedical acoustic signal processing — recovering event-bearing 4 kHz chest auscultation waveforms (`W` wheezes + `C` crackles + respiratory airflow + cardiac S1/S2) from 48 kHz dual-microphone smartphone recordings contaminated by time-varying multipath room reflections (up to 3 ms, modulation `< 12 Hz`) and instantaneous lung-sound leakage (`alpha < 1/3`) into the ambient microphone, followed by counterfactual event-free log-mel moment estimation (`location`, `scale`) for directional stethoscope-to-smartphone feature transfer (`lambda = 0.8`).
- **Not a toy/black-box wrapper**: Zero black-box `model.fit()` or stdin/stdout JSONL puzzle; exercises real `scipy.signal`, `scipy.linalg.solveh_banded`, `scipy.ndimage`, `torch`, and `torchaudio.compliance.kaldi.fbank` numerical pipelines.
- **Dockerfile & runtime**:
  - `FROM bmebench-base-neuro-signal:arm64` (authorized ARM64 stack image).
  - Keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1`.
  - Copies starter code cleanly to `/workspace/` and `/opt/reference/`. No network fetches, no GPU (`docker-compose.yaml` not needed), 100% deterministic offline execution, peak RSS `613.6 MiB` (`20%` of `3072 MiB` budget).
  - Both `tests/test.sh` and `solution/solve.sh` are executable (`+x`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination

- **Anti-shortcut & oracle integrity**:
  - `CONTRACT.md` specifies the physical signal model, operating parameter ranges, interfaces, and exact scoring formulas without leaking closed-form solver recipes (no mention of whitening kernels, sparse block-deviance support selection, cubic B-spline trajectories, iterative `(I - leak * H)^{-1}` deconvolution, commutator correction, or noise-bank skew calibration).
  - `solution/solve.sh` deterministically patches `Recording.recover` and `FrequencyTransfer.estimate` from `solution/recover.txt` and `solution/estimate.txt`. Neither script accesses `/tests/`, hidden seeds, or external data.
  - Verifier isolates candidate execution in a fresh subprocess (`worker_runner.py`), strips `/tests` from `sys.path`, blocks subprocess spawning (`Popen`, `os.system`, `os.fork`, `os.posix_spawn`, `multiprocessing.Process`), enforces 30 s per-clip timeout, and verifies reversed-order determinism (`<= 1e-8`) across all 12 regimes plus a pure-quiet boundary clip.
- **Fairness & headroom** (fresh unseen `MASTER_SEED = 20260917`, 12 regimes × 16 clips = 192 clips):
  - Wheeze preservation: `0.01974 / 0.0262` (**`+24.7%`** pooled; worst regime `0.03031 / 0.0520`, `+41.7%`)
  - Crackle preservation: `0.01959 / 0.0286` (**`+31.5%`** pooled; worst regime `0.04512 / 0.0580`, `+22.2%`)
  - Interference rejection: `0.04302 / 0.0618` (**`+30.4%`** pooled; worst regime `0.06343 / 0.0975`, `+34.9%`)
  - Quiet fidelity: `0.00880 / 0.0111` (**`+20.7%`** pooled; worst regime `0.01246 / 0.0143`, `+12.9%`)
  - Spectral offset: `0.04797 / 0.0599` (**`+19.9%`** pooled; worst regime `0.07314 / 0.1000`, `+26.9%`)
  - Modulation error: `0.03370 / 0.0410` (**`+17.8%`** pooled; worst regime `0.05286 / 0.0625`, `+15.4%`)
  - All 6 pooled metrics comfortably exceed the `>= 15%` fair oracle headroom bar, with zero flaky host-load microbenchmarks.
- **Baseline discrimination (`b-controls/logs/` + Harbor `nop`)**:
  - Harbor `nop`: **`0.0`** (`5/86`).
  - `ctrl2_bypass` (direct decimation + source-moment copy): **`0.0`** (`6/86`).
  - `ctrl3_static` (static 13-tap Wiener + median/MAD): **`0.0`** (`6/86`).
  - `ctrl4_strong_baseline` (quiet-gated `alpha` + 160 ms Hann block 13-tap Wiener + 2D mel inpainting): **`0.0`** (`8/86`).
  - `ctrl5_very_strong_classical` (exact algebraic leakage-free `z = x1 - alpha * x0` + burst gating + 80 ms Hann 13-tap WLS + STFT tonal/transient median separation + normative `features()`): **`0.0`** (`8/86`; fails every pooled SLA and all 12 regimes by `2.1×–6.3×`).

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

Verified directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle job (`bme-303-ieeejbhi-smartphone-based-detectio-oracle/bme-303-ieeejbhi-smartphone-base__J82rz4i`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`, `started_at: 2026-12-31T11:31:53Z`, `finished_at: 2026-12-31T11:33:25Z`
  - `verifier/results.json`: `86 / 86` checks passed across all 16 families (`0` failed), `elapsed_sec: 70.10`, `peak_rss_mib: 613.57`.
- **Nop job (`bme-303-ieeejbhi-smartphone-based-detectio-nop/bme-303-ieeejbhi-smartphone-base__xKz6u8P`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`, `started_at: 2026-12-31T11:33:35Z`, `finished_at: 2026-12-31T11:35:02Z`
  - `verifier/results.json`: `5 / 86` checks passed (`81` failed across all 16 families), `elapsed_sec: 59.38`, `peak_rss_mib: 585.23`.
- **Timestamp consistency**: Latest modification across `tasks/bme-303-ieeejbhi-smartphone-based-detectio/` was `2026-12-31 19:30:53 +08:00` (`11:30:53Z`), strictly prior to both Harbor runs (`11:31:53Z` and `11:33:35Z`). No files were modified after Harbor verification.

---

## 6. Direct Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Singleton-dimension `Recording.align` reference (`verify_bme303.py:313-314`)**: Calls `ref_rec.align(clip["clean_phone_48k"][None, :])[0]` and `ref_rec.align(clip["clean_bg_48k"][None, :])[0]` using `/opt/reference` SHA-256-verified code, matching `CONTRACT.md` word-for-word.
2. **Strict-inequality latent masks & zero-denominator handling (`verify_bme303.py:322-325`)**: Uses `np.abs(W) > 0.20`, `np.abs(C) > 0.32`, `E > 0.60`, `E < 0.15` on pre-interpolation latent arrays, excludes only when `denom <= 0.0`, and scores in `float64` with `<=` inclusive ceiling comparisons and `[0.70, 1.30]` norm ratio bounds — exact match to `CONTRACT.md`.
3. **Transfer error band slice & decomposition (`verify_bme303.py:334-337`)**: Computes `D = sub_render.astype(np.float64)[:, 2:45] - ideal_render.astype(np.float64)[:, 2:45]` (columns `2..44` inclusive, all 398 rows), `d = mean(D, axis=0)`, `spectral_offset = sqrt(mean(d**2))`, `modulation_error = sqrt(mean((D - d)**2))` — exact match to `CONTRACT.md`.
4. **Operating envelope & boundary probe (`synth_suite.py`)**: Every regime parameter (`g in [0.01, 0.05]`, `alpha in [0.08, 0.31]`, ambient level `3.0–8.5`, voiced ratio `0.08–0.92`, 2–5 echoes at lags `1..12`, modulation `0.4–10.5 Hz`, BIBO cap `<= 0.68`, wheeze/crackle specs, rustle/sensor/HF noise specs, and pure-quiet `g=0.01, alpha=0.12, sensor SD=0.002` boundary clip) strictly obeys `CONTRACT.md`.
5. **Reversed-order determinism & isolation (`verify_bme303.py:473-495`, `worker_runner.py`)**: Re-runs clip 0 of all 12 regimes in reverse order inside a fresh isolated worker enforcing `max |diff| <= 1e-8` on `wave`, `location`, and `scale`, matching `CONTRACT.md`.

---

## Final Decision

- **Status**: `ready_for_luna`
- **Score**: `96 / 100`
- **Defects**: `[]` (none)
