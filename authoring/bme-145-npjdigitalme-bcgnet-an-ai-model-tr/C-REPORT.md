# Role C Independent Quality, Real-BME-Systems Authenticity & Anonymity Audit — `bme-145-npjdigitalme-bcgnet-an-ai-model-tr`

**Verdict**: **`ready_for_luna`** | **Score**: **`95 / 100`** | **Defects**: **`0`**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Upstream Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication year (`2025–2026`) | `seed_spec.json`: `"pub_year": 2026` (*npj Digital Medicine*, DOI `10.1038/s41746-026-02885-y`; supplied 16-page medRxiv 2025 full text) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists (`57,477` chars) | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` exists (`2,483,772` bytes, valid `%PDF-1.5` header, 16 pages) | PASS |
| `PROVENANCE.md` mapping | Explicitly maps full-text §§1, 2.1, 2.3–2.7, 4.2–4.4, Tables 3 & 5, and Eqs (1)–(11) to concrete upstream repo modules (`wuji_dl/ops/res_block1d.py`, `models/heads.py`, `data/extractors.py`, `models/sleep_net_zero.py`, `configs/ahi/*.yaml`, `tasks/ahi.py`, `metrics/event_eval.py`) | PASS |
| Upstream repo `head_sha` | `git -C upstream-repo rev-parse HEAD` == `7a7d0e6aee18208fb5b152c5cedde31ea8445ae5` (exact match to `seed_spec.json`) | PASS |
| Substantive source-code integration on critical path | Verified directly against `upstream-repo/`: `wuji_dl/ops/res_block1d.py` is reused verbatim in `environment/residual.py`; `seqProj` from `models/heads.py` is reused in `environment/heads.py`; `BaseExtractor` & `default_extractor` from `data/extractors.py` are reused in `environment/extractors.py`; `ResNetFeatureExtractor`, `ChannelHead` (`SleepNetZeroHead`), and the 5-branch gated `Monitor` (`SleepNetZeroPretrained`) from `models/sleep_net_zero.py` run directly on the critical scoring path (`event` axis) with `calibration.bin` (`137,740` bytes). Role B proved `ctrl2_standalone_bypass` (`Monitor.forward` tamper) fails `0.0` immediately on integrity check. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- Ran an automated case-insensitive regex scan across **every file** under `tasks/bme-145-npjdigitalme-bcgnet-an-ai-model-tr/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title/keywords (`bcgnet`, `600k`, `under-pillow`), authors/org (`Shigeng`, `Chen`, `fiveseasons`, `wuji_dl`, `SleepNetZero`, `wxmodel`), venue/DOIs/URLs (`npj`, `Digital Medicine`, `10.1038`, `10.1101`, `medrxiv`, `bioRxiv`, `arXiv`, `github.com`, `gitlab.com`, `http://`, `https://`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group/paths (`labdata`, `/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Result**: **`0` hits** across the entire task directory.
- `task.toml` verified: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- No task-root `README.md`, no stray archives, no `__pycache__`, and no stray Docker images (`bmebench-b-bme-145-*`).

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic BME Computation**: Genuine contactless pressure-pad ballistocardiography (BCG) + respiratory + inspiratory snore signal restoration under time-varying bounded preload (`[0.5, 1.5]`), sparse causal preload-affine bed vibration transmission (`delays 0..20`), sub-`0.06 Hz` pad drift, and sensor noise, coupled directly to the frozen calibrated 5-branch multi-rate 1D ResNet + RotaryContext + `seqProj` sleep-event monitor (`2 Hz` flow, `50 Hz` cardiac, `400 Hz` snore, `4 Hz` instantaneous HR, `4 Hz` standardized respiratory volume → `1 Hz` event probability). Not an offline JSONL puzzle and not a generic `model.fit()` wrapper.
- **Dockerfile & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, preserves default `root` user, sets single-threaded BLAS/OpenMP/MKL env vars, and copies only public workspace files.
  - Runs 100% offline, CPU-only (`gpus = 0`), deterministic (`max_abs_diff = 0.000e+00` on repeated `A -> B -> A` probes for both `force` and `transfer` workers).
  - Concurrent peak memory: **`1594.04 MiB`** (`grader=857.82 MiB`, `force=736.22 MiB`, `transfer=596.53 MiB`), well within the `<= 3072 MiB` (`3 GiB`) budget.
  - Execution time: **`76.942 s`** verify (`93 s` Harbor total) vs `570 s` inner / `600 s` outer timeout (`7.8×` headroom).
  - Both `tests/test.sh` and `solution/solve.sh` are executable (`chmod +x`), and `tests/test.sh` cleanly traps exit and guarantees fallback `results.json` + `reward.txt`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **No Recipe Leakage / Non-Triviality**: `environment/CONTRACT.md` clearly specifies the forward sensor physics, bench reference conventions, interfaces, and SLA limits without leaking any closed-form solver algorithm ("No prescribed internal filter, padding, rounding or peak tie rule applies to your estimates"). The problem is neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem.
- **100% Fairness & Headroom**:
  - Every checked requirement—file immutability, `# BEGIN EDIT`/`# END EDIT` bounds, isolated persistent workers, standalone `Monitor.transfer` independence, variable duration `T=60/120` bounds, `[0, T)` range bounds, `[10r, (T-10)r)` scoring window, float64 scoring precision, two-row CPU monitor batching, and exact inclusive pooled/worst RMSE limits—is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`.
  - Oracle achieves **`39.30%` to `69.88%` headroom** across all 12 SLA metrics (minimum `39.30%` on `pooled_cardiac`, well above the `>= 15%` threshold), with zero host-load microbenchmarks.
- **Honest Solution**: `solution/solve.sh` copies `solution/recovery.py` into `/workspace` and wires only the `# BEGIN EDIT` / `# END EDIT` bodies in `extractors.py` and `model.py`. `recovery.py` performs pure deterministic NumPy/SciPy signal processing (Wald-selected Huber-IRLS preload-affine unmixing, joint drift/flow basis separation, template-aligned low-rank cardiac complex reconstruction, STFT time-frequency snore denoising, template-matched sub-sample J-center HR estimation, and band-limited spectral volume integration) with zero `/tests/` access or cheating.
- **Baseline Discrimination (4 Private Controls in `authoring/.../b-controls/`)**:
  - `nop`: **`0.0`** (`20/105` checks; fails all 6 axes across all 12 regimes + standalone transfer probe).
  - `ctrl2_standalone_bypass` (modifies `Monitor.forward`): **`0.0`** (`8/9` checks; immediate integrity abort).
  - `ctrl3_decoupled_static` (linear preload, lags 0..5 static OLS, integer peaks, cumtrapz): **`0.0`** (`23/105` checks; fails all 6 axes).
  - `ctrl4_strong_competent` (genuinely competent classical DSP baseline: PCHIP preload, 42-tap lags 0..20 preload-affine ridge OLS, drift HP before preload division, zero-phase Butterworth bandpasses, 3-point parabolic sub-sample J-peaks, highpassed `cumulative_trapezoid` volume): **`0.0`** (`39/105` checks; fails **all 6/6 axes** on both pooled and worst-regime SLAs across all 12 regimes: e.g., `pooled_hr=0.0717 > 0.0361`, `pooled_vol=0.1375 > 0.0546`, `pooled_flow=0.0467 > 0.00922`, `pooled_cardiac=0.0198 > 0.00434`, `pooled_snore=0.0190 > 0.0177`, `pooled_event=0.0842 > 0.0325`).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Directly inspected Role B's Harbor 0.28.0 trial artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

| Trial | Path | `reward.txt` | `result.json` Reward | `exception_info` | Hidden Checks | Elapsed / Peak RSS |
|---|---|---:|---:|---|---|---|
| **Oracle** | `bme-145-npjdigitalme-bcgnet-an-ai-model-tr-oracle/bme-145-npjdigitalme-bcgnet-an-a__cz7UB5j` | **`1.0`** | `1.0` | `null` | **`105 / 105`** (17/17 families) | `76.942 s` / `1594.04 MiB` |
| **Nop** | `bme-145-npjdigitalme-bcgnet-an-ai-model-tr-nop/bme-145-npjdigitalme-bcgnet-an-a__ny2mWk9` | **`0.0`** | `0.0` | `null` | **`20 / 105`** (`85` failed) | `21.27 s` / `1389.27 MiB` |

- Both trials share identical `task_checksum = 2e6fde32ead8f3bd4b967dd628065eef77e6b545945ecd26af2a7c52244d48d9`.
- All 6 `IMMUTABLE_SHA256` digests and both `EDITABLE_PREFIX` byte lengths/hashes in `tests/verify_b.py` match the exact files currently on disk in `tasks/.../environment/`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) (PASS)

1. **Flow Derivative, 2 Hz Decimation & Volume Standardization** (`tests/bench_gen.py:239-250` vs `CONTRACT.md` §Reference signals):
   - Verified exact 50 Hz centered 2-point difference `(vol50[2:] - vol50[:-2]) * 25.0`, first-order one-sided endpoints `* 50.0`, division by `1.5`, `ref_flow = flow50[::25]`, `flow500 = np.interp(t500, t50, flow50)` (linear with final-value hold), and `ref_vol = (vol4 - mean(vol4)) / std(vol4, ddof=0)` over all `4T` samples. **100% exact match.**
2. **Instantaneous Heart Rate Knots & Cardiac/Snore Polyphase Resampling** (`tests/bench_gen.py:290-293, 343, 388` vs `CONTRACT.md` §Reference signals):
   - Verified continuous J-centers strictly in `(0, T)` (no beat at `t=0`), `knots_t = j_times[1:]`, `knots_rr = np.diff(j_times)`, `np.interp(t4, knots_t, knots_rr)` (piecewise linear, constant outside, exact on tie), `ref_hr = 60.0 / rr4`, and `resample_poly(..., padtype="constant", cval=0.0)` with `(1, 10)` for cardiac and `(4, 5)` for snore. **100% exact match.**
3. **Scoring Window, Float64 Reduction, Two-Row Batch & Standalone Transfer Probe** (`tests/verify_b.py:277-281, 412-431, 460-492` vs `CONTRACT.md` §Reference signals & §Binary acceptance):
   - Verified `window_rmse` slices `[10*rate : (T-10)*rate]` in `float64`, `BOUNDS` and `LIMITS` match `CONTRACT.md` to every digit with inclusive `<=`, frozen `pipeline.monitor()` evaluates the two-row batch `[clean_tok, sub_tok]` in CPU `torch.inference_mode()`, and `standalone_transfer_clean_signal_probe` enforces worst-regime HR/Vol bounds on clean `(ref_flow, ref_cardiac)` to block cross-stage steganography. **100% exact match.**
4. **Physical Generator Parameter Compliance** (`tests/bench_gen.py`):
   - Verified preload strictly in `[0.5, 1.5]`, sparse causal taps strictly in `0..20` affine in instantaneous preload with zero pre-zero drive, pad drift strictly `< 0.06 Hz` (`[0.002, 0.053] Hz`), noise `sigma_p <= 0.022 < 0.05 FU` and `sigma_w <= 0.0065 < 0.012 FU`, breathing fundamental in `[0.112, 0.348] Hz` (`0.11–0.35 Hz`), and J-lobe width in `[12.2, 21.8] ms` (`12–22 ms`). **100% exact match.**

---

## 7. Final Scoring Breakdown

- Paper & Upstream Repo Grounding: **20 / 20**
- Day-1 Anonymity & Hygiene: **15 / 15**
- Real-BME-Systems Authenticity & Resource Compliance: **20 / 20**
- Anti-Shortcut, Fairness, Headroom & Baseline Discrimination: **25 / 25**
- Native Harbor 0.28.0 Receipt & Ground-Truth Spot-Check Verification: **15 / 15**
- **Total**: **`95 / 100`** — Approved **`ready_for_luna`**.
