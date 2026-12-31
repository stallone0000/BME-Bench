# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-277-neurips-physiowave-t-token-efficie`
- **Theme / Stack**: `T01_BSP` / `neuro-signal`
- **Audit Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2026` (valid in `{2025, 2026}`), official repo `https://github.com/foreverblue816/physiowave`, `head_sha = 3c8711fc422e55cdc8f6ec290f1dcb02aa3974de`.
- **Full-Text Paper Artifacts**:
  - `authoring/.../paper.txt`: exists (symlink to prefetched), **100,006 bytes** (`>= 14,000` chars).
  - `authoring/.../paper.pdf`: exists (symlink to prefetched), valid **PDF 1.7** (`%PDF-1.7`, `5,800,855` bytes).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping from Paper Sections/Equations/Figures (`§§3.1–3.4`, `§4.1`, `§§4.3, 5.5`, `§§5.1–7`) to verified upstream files (`wavelet_modules.py`, `physiowave/eeg_c1/routes.py`, `physiowave/eeg_c1/model.py`, `physiowave/fusion/model.py`). Transparently documents venue nuance and MIT license preservation (`UPSTREAM-LICENSE`).
- **Official Upstream Repository (`upstream-repo/`)**: Present on disk at exact verified `HEAD = 3c8711fc422e55cdc8f6ec290f1dcb02aa3974de`. All four referenced source files exist.
- **Substantive Source-Code Integration on Critical Execution Path**:
  - Running `diff -u <(python3 authoring/.../extract.py) tasks/.../environment/frontend.py` confirms **byte-for-byte exact match** with the upstream-extracted starter.
  - The frozen 5,589-byte prefix of `environment/frontend.py` (SHA-256 `6630aa2fa12c1f1e0592468b0488a7e4e1e3c71433a792247f08f23f2d1a7249`) incorporates `ScaleFold`'s dynamic wavelet block statistics, adaptive scale folding, and synthesis filter (`_block_stats`, `_alpha`, `_synthesise`, `forward`) plus `apply_patch_mask_to_signal`, `patchify`, and `normalize_patches`.
  - Both the oracle (`solution/decoder.inc` consumes `features` from `Mixer.tokens` for patch-slope outlier suppression) and the verifier (`Shape` metric computed via independent frozen `RefMixer.tokens`; `ctrl2_bypass` rejected with `0.0` via AST override check and runtime feature-parity spy) enforce genuine execution through the upstream front end.

---

## 2. Day-1 Anonymity & Hygiene Check (PASS)

- **Agent-Visible Provenance Leak Scan (`instruction.md`, `environment/**`)**: Zero leaks of paper title, authors (`Yanlong Chen`, `Simone Benatti`, `Luca Benini`, `Cuntai Guan`, `Yawei Li`), venue (`NeurIPS`, `TPAMI`, `IEEE`), DOI, arXiv ID (`2611.08969`), GitHub/GitLab URLs, `http(s)://`, or upstream identifiers (`PhysioWave`, `ScaleFold`, `SoftGate`, `RALFCore`). No task-root `README.md` exists.
- **Infrastructure / Local Path / Mirror Scan (entire `tasks/bme-277-neurips-physiowave-t-token-efficie/`)**: Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Dockerfile (`environment/Dockerfile`)**: Uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch caps (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), copies only `*.py CONTRACT.md`.
- **Resource & Determinism Compliance**: CPU-only, 100% offline, deterministic and stateless across sessions (verified `max |diff| <= 1e-5` after an intervening session). Observed Harbor oracle peak RSS = **1348.88 MiB** (`<= 3072 MiB`), verifier runtime = **33.13s** (`<= 500s` worker / `600s` Harbor timeout).
- **Biomedical Authenticity**: Genuine multichannel scalp EEG inverse reconstruction problem combining spherical volume-conduction leadfields (`C in {24, 32}`, `f in {256, 512} Hz`, `K in {5, 6, 7}` physiological dipole generators with alpha/beta/gamma rhythms, spindles, K-complexes, and local activity), fractional per-window split-clock restarts, persistent packet dropout, 8 physical contact-fault mechanisms, and undecimated `sym4` multiscale wavelet-token evaluation. Neither a JSONL puzzle nor a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Anti-Shortcut & Non-Leakage**: Coupled blind spatiotemporal inverse problem (not self-fuzzable or self-certifiable). `CONTRACT.md` specifies conventions, physical envelope, and scoring formulas cleanly without leaking any closed-form solver algorithm.
- **Oracle Integrity**: `solution/solve.sh` only appends `solution/decoder.inc` below `# BEGIN SUBMISSION` in `/workspace/frontend.py`. Zero reads of `/tests/`, zero external data/checkpoints, zero cheating.
- **100% Fairness & Headroom**: Every enforced check (prefix/AST immutability, unrelated CWD import, input/parameter immutability, output shapes/dtypes/ranges/masks, determinism/statelessness, all 6 metrics and exact pooled/regime limits, 500s / 3 GiB limits) is explicitly derivable from `instruction.md` + `CONTRACT.md`. Oracle clears `>= 15%` headroom on every continuous SLA:
  - **Pooled headroom**: `Gap` 23.9%, `Fault` 18.1%, `Intact` 32.0%, `Clock` 40.2%, `Shape` 17.3%, `Trust` 43.4%.
  - **Worst-regime headroom**: `Gap` 24.8% (`R11`), `Fault` 18.2% (`R11`), `Intact` 28.2% (`R05`), `Clock` 36.4% (`R02`), `Shape` 16.6% (`R11`), `Trust` 38.1% (`R09`).
- **Wrong-Control & Strong-Baseline Discrimination**: Inspected Role B's `b-controls/` implementations and execution receipts:
  - `ctrl1_nop`: `0.0` (unchanged starter caught)
  - `ctrl2_bypass`: `0.0` (frozen `Mixer.restore` override caught)
  - `ctrl3_decoupled`: `0.0` (failed all 12 regimes and all 6 pooled SLAs)
  - `ctrl4_strong_baseline` (genuinely competent ~215-line solver with spectral HF noise estimation, Huber/Cauchy IRLS subspace + eigengap rank selection, alternating LS polish, parabolic sub-sample xcorr delay estimation, window-level unshifting, and Wiener local residual recovery): `0.0` (failed **10/12 regimes** and **2 pooled SLAs** `Intact=1.4871>1.195`, `Trust=0.0519>0.0295`).
  - `ctrl5_strong_thresh_q` (`ctrl4` + calibrated thresholded `q`): `0.0` (failed **6/12 regimes** on `Intact` and 2 on `Trust`, plus pooled `Intact=1.4871>1.195`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

All files under `tasks/bme-277-neurips-physiowave-t-token-efficie/` have mtimes (`15:59–16:35`) strictly preceding the Harbor runs (`16:36:16` / `16:37:15`), and both trials share identical `task_checksum = ad50f1ccdea6d87110c15a8b248fc69283e731a76dda245b7c000889fb7e3f54`:

- **Oracle** (`synth/b-verify-jobs/bme-277-neurips-physiowave-t-token-efficie-oracle/bme-277-neurips-physiowave-t-tok__gUPD5qQ`):
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `rewards.reward: 1.0`
  - `verifier/results.json`: `48/48` passed across all 14 families (`integrity_and_contract`, `R01`–`R12`, `pooled_sla`), `elapsed_sec = 33.126`, `peak_rss_mib = 1348.88`.
- **Nop** (`synth/b-verify-jobs/bme-277-neurips-physiowave-t-token-efficie-nop/bme-277-neurips-physiowave-t-tok__zjmrixK`):
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `rewards.reward: 0.0`
  - `verifier/results.json`: `0/1` (`Starter frontend.py is unchanged`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Clock Acquisition Convention & Sign**: `CONTRACT.md` defines received sample `n` as linear interpolation of `Y` at `clip(n - h, 0, T - 1)`, with `h_est` signed identically, exact `0` on `b < 12` and `c < floor(2C/3)`, bounded by `[-D, D]` (`D = floor(f/24)`), and `Clock` scored via `mean(min(5, 1000 * |h_est - h| / f))` on `b >= 12, c >= floor(2C/3), recv >= 4`. `b_phantoms.py` (`_apply_delay_linear`) and `b_verify.py` (`_validate_outputs`, `_score_session`) match this specification verbatim.
2. **Intact Metric Denominator & Subset `S`**: `CONTRACT.md` defines `S` as `G` restricted to `b >= 12, c >= floor(2C/3)` (including zero-delay draws) and divides MSE on `S` by `sigma^2 * 80 / f + (a / 2)^2`. `b_phantoms.py` records `local_rms_actual` after any amplitude scaling, and `b_verify.py` computes `denom = (sess["sigma"] ** 2) * (80.0 / float(f)) + (sess["local_rms"] / 2.0) ** 2` and `S_mask[12:, C_sync:, :] = G_mask[12:, C_sync:, :]` verbatim.
3. **Shape & Trust Metrics**: `b_verify.py` instantiates an independent frozen `RefMixer(f)` with identical weights, `sym4` level-3 SWT, synthesis kernel, block stats, and normalization to `environment/frontend.py`'s `Mixer(f)` (also verified on every call via runtime spy tolerance `<= 1e-5`), computes `Shape` on `float32`-cast whole windows before selecting `M | F` with `float64` RMS reduction, and computes `Trust = sum(|q - Q| on F | G) / count(F)` where `Q = 1 / (1 + (RMS(A) / 0.55)^2)` (`1.0` on `G`, `0.0` on `M`). Matches `CONTRACT.md` verbatim.
