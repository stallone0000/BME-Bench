# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-260-iclr-physllm-harnessing-large-lang`

**Verdict**: **`ready_for_luna`**  
**Score**: **`96 / 100`**  
**Subdomain / Stack**: `T08_BSWS` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only)  
**Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper + Official Repo Grounding (PASS)

| Check | Evidence Verified on Disk | Status |
|---|---|---|
| Publication Year (`2025–2026`) | `seed_spec.json`: `pub_year = 2026`, venue `ICLR` (`arXiv:2505.03621v2`, 5 Mar 2026) | PASS |
| Full-Text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt`: `70,286` chars (`73,656` bytes) | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf`: valid PDF v1.7, `20` pages, `4,849,382` bytes (`PhysLLM: Harnessing Large Language Models for Cross-Modal Remote Physiological Sensing`) | PASS |
| `PROVENANCE.md` Section ↔ Repo Mapping | Maps §§3.1–3.3, §§4.1–4.5, Apps. A–H, Eqs. (1–34), Algorithm 1 to exact upstream files (`neural_methods/model/MLLMTrack/New.py:445–519`, `PhysLLM_real.py:349+`, `evaluation/post_process.py`, etc.) and transparently documents upstream bug fixes (`_ewma_filter` time axis, population std `correction=0`, `epsilon=1e-5`) and scope boundary | PASS |
| Official `upstream-repo/` Exact SHA | `git rev-parse HEAD == 834fb058be01845260a81b71c5a99dd888aa87d8` (exact match to `seed_spec.json`) | PASS |
| Critical-Path Source Integration | `environment/series.py` integrates upstream `TimeSeriesMoudle` (as `PulseSeries`: 3-level `coif6` DWT/IDWT + `_norm` + `_ewma_filter(alpha=0.8)` + `dwt_ratio=0.20` subband blend); `environment/post_process.py` integrates upstream `_next_power_of_2`, sparse Whittaker `_detrend`, `power2db`, and `_calculate_fft_hr`. Verifier enforces exact prefix SHA-256 and bitwise `<= 1e-12` `PulseSeries(1200).forward` execution between Stage 1 and Stage 2 (`control2_standalone_bypass == 0.0`). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- Recursive case-insensitive regex audit across all files under `tasks/bme-260-iclr-physllm-harnessing-large-lang/` for paper title, author names, venue (`ICLR`), arXiv/bioRxiv IDs, DOIs, GitHub/GitLab URLs, model/dataset names (`PhysLLM`, `DeepSeek`, `UBFC`, `MMPD`, `BUAA`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`):
  - **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: **0 leaks**.
  - **Solution files (`solution/**`)**: **0 leaks**.
  - **Hidden verifier (`tests/**`)**: **0 provenance/PII/infra leaks** (only one generic biomedical term `rPPG` in `tests/generator.py` docstring).
- `environment/LICENSE` is the unmodified Responsible AI Source Code License v1.1 required by upstream §3.1/§3.2 and contains zero paper/author/repo provenance.
- `task.toml` confirms `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Two-stage contactless optical physiological sensing pipeline: (1) recovering a signed, standardized multi-harmonic blood volume pulse (preserving respiratory rate and amplitude modulation and reflected-wave dynamics) from 8 regional skin proxies under lagged/drifting motion and illumination optical coupling, multi-site tracking dropouts, shared glitches, and baseline drift; (2) passing the recovered waveform through the fixed upstream PyTorch/PyWavelets `PulseSeries(1200).forward` transfer function; and (3) tracking 1-second local instantaneous heart rate across 69 reporting centers from the stabilized single-channel output. Neither an offline JSONL puzzle nor a generic black-box `model.fit()` wrapper.
- **Docker & Runtime Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, preserves default `root` user, pins CPU thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically (`det=True`, `order_indep=True` in both stages), and stays well under `3 GiB` RAM (`661.2 MiB` oracle peak RSS, `658.5 MiB` nop peak RSS).
- **Solution Integrity**: `solution/solve.sh` strictly appends `solution/series.inc` and `solution/post_process.inc` below the `# EDIT BELOW` markers in `/workspace/series.py` and `/workspace/post_process.py` with zero `/tests/` access or side channels.

---

## 4. Anti-Shortcut, Fairness & Role B Repair Verification (PASS)

- **No Algorithm Leakage**: `CONTRACT.md` specifies exact acquisition physics, array conventions, hard invariants, transfer function specification, and grading formulas without leaking solver recipes.
- **Anti-Side-Channel & Anti-Steganography Enforcement**: Stage 1 and Stage 2 run in separate Python subprocesses with isolated `TMPDIR`, workspace write-isolation snapshots (`stage1_no_workspace_writes`, `stage2_no_workspace_writes`), zero-stdout enforcement, and 24 clean Stage-2-only independence probes (`stage2_independent_clean_waveforms`) that bypass `recover()`.
- **Previous `needs_b_repair` Defects Fully Resolved**:
  1. Replaced the uncontracted 300 s Stage-1 cutoff in `tests/evaluate.py` with a shared `SUITE_BUDGET_SEC = 575.0` remaining-time budget aligned to the contracted 600 s suite limit (`s1_timeout = max(30.0, SUITE_BUDGET_SEC - elapsed)`, `s2_remaining = SUITE_BUDGET_SEC - elapsed`).
  2. Wrapped both Stage-1 and Stage-2 `subprocess.run` calls in `try ... except subprocess.TimeoutExpired` with pre-Stage-2 budget exhaustion handling and guarded JSON meta parsing, ensuring genuine timeouts exit `0` with structured 81-case `results.json` (`reward = 0.0`) and zero `grader_error: evaluate_crash`.
- **Competent Baseline Failure (`authoring/.../b-controls/summary.json`, re-run post-repair)**:
  - `control1_nop`: `reward = 0.0` (`16/81` passed).
  - `control2_standalone_bypass`: `reward = 0.0` (`7/81` passed; immediately caught by `prefix_series.py` and `upstream_instrument_forward`).
  - `control3_decoupled_static`: `reward = 0.0` (`37/81` passed; fails 4/5 pooled + 12/12 conditions).
  - `control4_strong_competent_baseline` (bug-free 4-lag static ridge OLS + `[0.45, 7.5]` Hz zero-phase BP + robust IVW fusion + 4 s parabolic Hann STFT + median smoothing): passes 16/16 interface/bounds/Stage-2 checks, fails `reward = 0.0` (`54/81` passed; fails 27 quantitative checks across 11/12 hidden conditions plus pooled Waveform `0.2774 > 0.159` and Slope `0.3545 > 0.185`).

---

## 5. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md` (PASS)

1. **Reference Heart Rate & Phase Integration (`tests/generator.py:130-136` vs `CONTRACT.md:24`)**:
   - `C_IDX = np.arange(90, 1111, 15)` produces exact 69 report centers `c = 90 + 15j` (`j = 0..68`).
   - `phi[1:] = phi[0] + np.cumsum(hr[1:] / 1800.0)` and `r[j] = np.mean(hr[c-14:c+16])` are algebraically identical to `60 * (phi[c+15] - phi[c-15])` over the exact 30 samples `c-14..c+15` inclusive. Exact match.
2. **Five Loss Formulas, Float64 Thresholds & Pooling (`tests/evaluate.py:40-53, 100-115, 366-390` vs `CONTRACT.md:28-38`)**:
   - Exact match on `RMS(w - y)`, `RMS(D(w - y)) / RMS(Dy)` (unpadded `np.diff`), `RMS(E(w) - E(y))` with 60-sample uncentered half-open windows `v[c-30:c+30]`, `mean(|h - r|)`, and `mean(|D(h - r)|)`. All 10 float64 ceilings match `CONTRACT.md` verbatim with `<=` pass semantics.
3. **Hard Output Bounds & Prefix Hashes (`tests/stage1_runner.py:21-40`, `tests/stage2_runner.py:21-38`, `tests/evaluate.py:34-38` vs `CONTRACT.md:19-22`)**:
   - Verified SHA-256 prefix hashes match `environment/series.py[:2149]` and `environment/post_process.py[:1868]` right through `# EDIT BELOW\n`.
   - Stage-1 bounds (`|mean| <= 1e-6`, `|std(ddof=0) - 1| <= 1e-6`, `max|w| <= 6.0`) and Stage-2 bounds (`[40, 180]` bpm, consecutive step `<= 24.0 + 1e-11` IEEE-754 ULP tolerance) match `CONTRACT.md` fairly and exactly.

---

## 6. Verified Role B Native Harbor 0.28.0 Receipts (PASS)

Both Harbor runs executed **after** the `tests/evaluate.py` repair (`mtime 15:03:49`) with identical `task_checksum = 23f9b263ac84006cec21ddff476f458e3cb1cf4eab7447a3ad6c382dac244f78`:

| Receipt | Trial ID | `reward.txt` | `exception_info` | Hidden Checks | Verify Runtime | Peak RSS |
|---|---|---:|---|---|---:|---:|
| Oracle | `bme-260-iclr-physllm-harnessing__775HLrT` | `1.0` | `null` | `81 / 81` pass | `30.75 s` (`19.5x` < `600 s`) | `661.2 MiB` |
| Nop | `bme-260-iclr-physllm-harnessing__z3m6tmw` | `0.0` | `null` | `16 / 81` pass (`65` fail) | `27.92 s` | `658.5 MiB` |

**Oracle Headroom Summary** (all metrics `>= 15%` both pooled and on worst single condition):
- **Pooled**: Waveform `+34.4%`, Slope `+28.7%`, Amplitude `+54.3%`, Rate `+47.8%`, Rate change `+37.3%`.
- **Worst Single Condition**: Waveform `+22.6%` (`C08`), Slope `+15.4%` (`C08`), Amplitude `+34.0%` (`C08`), Rate `+43.9%` (`C02`), Rate change `+21.0%` (`C02`).

---

## 7. Final Decision

All mandatory audit gates pass with zero defects. Approved as **`ready_for_luna`** for independent Harbor preflight and `gpt-6.2-sol medium` difficulty gating.
