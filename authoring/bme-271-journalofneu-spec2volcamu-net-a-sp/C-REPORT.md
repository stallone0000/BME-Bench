# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2)

- **Task ID**: `bme-271-journalofneu-spec2volcamu-net-a-sp`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 CPUs, 4096 MiB RAM)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Real Defects**: **`0`**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Audit Check | Verification Evidence | Result |
|---|---|---|
| Publication Year | `seed_spec.json`: `pub_year = 2025` (`Journal of Neural Engineering`, DOI `10.1088/1741-2552/ae15bf`) | **PASS** |
| Full-Text Paper (`paper.pdf` + `paper.txt`) | `paper.pdf`: valid PDF v1.7, 16 pages, 2,444,931 bytes (`pdfinfo` verified); `paper.txt`: 56,769 bytes (`>= 14,000` chars) | **PASS** |
| Official Upstream Repo & Pinned SHA | `upstream-repo/` exists; `git rev-parse HEAD` = `ce9222c374a5a78f0818eb7c09e8c3799d4f11b7`, exact match to `seed_spec.json` and `PROVENANCE.md` | **PASS** |
| Concrete Section/Eq → Repo Mapping | `PROVENANCE.md` maps §§2.1–2.3, §§3.1–3.6, §§4–5, Fig 1, Table 1, Eqs (1)–(3) to `Spectrogram2fMRI.py`, `vmunet/vmunet.py`, `vmunet/vmamba.py`, `losses.py`, `process_data.py`, `data_cfg.py`, `utils.py`, `train_Spectrogram2fMRI.py` | **PASS** |
| Substantive Upstream Code on Critical Path | `environment/instrument.py` embeds verbatim upstream `MultiScaleConv` & `TimeSelfAttention` (`Spectrogram2fMRI.py`) and 4-direction `Spatial.forward_corev0` (`vmunet/vmamba.py` `SS2D.forward_corev0`) with pure-PyTorch CPU `selective_scan_fn` inside the fixed `features`, `maps`, and `volumes` cascade operators. `ctrl2_standalone_bypass` verified `0.0`. | **PASS** |
| Public Handoff Integrity | All 7 public files (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/instrument.py`, `environment/model.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. | **PASS** |

---

## 2. Day-1 Anonymity & Zero Provenance / Infrastructure Leak Audit

Regex scans across all agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and the full task directory (`tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/**`) confirmed:

- **Zero provenance leaks**: No paper title, author names (`Dongyi He`, `Shiyang Li`, `Bin Jiang`, `He Yan`), venue (`Journal of Neural Engineering`), DOI (`10.1088/1741-2552/ae15bf`), arXiv ID (`2505.09521`), GitHub/GitLab URLs (`hdy6438`), model names (`Spec2VolCAMU-Net`, `VMUNet`, `VMamba`), or dataset names (`NODDI`, `Oddball`, `CN-EPFL`).
- **Zero host/infra leaks**: No local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Engineering Computation**: Couples scalp EEG log-power spectrogram inverse reconstruction (under electrode cap displacement, per-region Gaussian frequency peak shifts, overlapping non-stationary coherent interference, broadband sensor offsets, high-energy transients, full-epoch electrode dropouts, and unlogged recorder scale switching) with the fixed upstream multi-scale time-frequency attention encoder (`features`), 4-direction selective state-space spatial basis operator (`maps`), and subject-specific neurovascular BOLD calibration (latent opposing-network vigilance bouts, nonlinear sigmoidal history-dependent vascular gain, biphasic regional HRF kernels, directed conservative neighbor drainage, and corrupted paired calibration volumes). Not a stdin/stdout JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Container & Resource Compliance**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` and preserves default `root` user.
  - 100% offline, deterministic, CPU-only (`CUDA_VISIBLE_DEVICES=""`, single-thread BLAS/PyTorch per worker).
  - Peak combined memory (`VmHWM` across parent + both persistent workers) = `1546.32 MiB <= 2016.0 MiB` (`+23.3%` headroom, well within the `<= 3 GiB` cap).
  - Zero stray `bme-271` Docker containers or images left on host.

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit

- **Non-Triviality & Zero Recipe Leakage**: `CONTRACT.md` specifies the complete physical/statistical acquisition model, vascular coupling equations, execution boundaries, and exact float64 scoring formulas without leaking closed-form inference algorithms. The coupled latent-process + non-convex inverse problem cannot be self-fuzzed or solved via trivial KKT certification.
- **Oracle Solution Cleanliness**: `solution/solve.sh` only injects `restore.inc` and `calibrate.inc` into `/workspace/model.py`; zero references to `/tests/` and zero runtime file mutation (`files_unchanged_during_execution` passed).
- **Wrong-Control Discrimination (Verified Against `b-controls/r2/out/*/results.json`)**:
  - `ctrl1_nop` (untouched starter): **0.0** (`3/4`, `NotImplementedError`)
  - `ctrl2_standalone_bypass` (bypasses `features`/`maps`/`volumes`): **0.0** (`1/3`, enclosing AST failure)
  - `ctrl3_decoupled_naive` (nominal ridge + OLS): **0.0** (`17/42`, fails all 5 metrics across all 4 regimes)
  - `ctrl4a_strong_no_vigilance` (252-line strong Stage 1 + Stage 2 without latent vigilance): **0.0** (`22/42`; passes Source `0.1694`, fails all 4 BOLD metrics across all 4 regimes: Volume `0.6000`, Structure `0.4101`, Active `0.4473`, Quiet `0.0662`)
  - `ctrl4b_strong_no_scale_interf` (197-line strong Stage 1 without scale/interference + full Stage 2 with vigilance HMM): **0.0** (`17/42`; fails all 5 metrics across all 4 regimes: Source `0.4578`, Volume `0.6101`, Structure `0.4335`, Active `0.4656`, Quiet `0.1014`)
  - `ctrl5_r1_winner` (archived Round-1 `gpt-6.2-sol medium` winning strategy, `sha256=f9c4ac94...`): **0.0** (`22/42`; fails Source `0.3457`, Volume `0.6058`, Structure `0.3523`, Active `0.5082` across all 4 regimes)

---

## 5. Role B Native Harbor 0.28.0 Receipts Verification

Directly inspected Harbor 0.28.0 output artifacts without redundant re-run:

1. **Oracle Job** (`synth/b-verify-jobs/bme-271-journalofneu-spec2volcamu-net-a-sp-oracle/bme-271-journalofneu-spec2volcam__FeUsBz6`):
   - `verifier/reward.txt` = **`1.0`**
   - `result.json`: `agent_info.name = "oracle"`, `exception_info = null`, `verifier_result = {"rewards": {"reward": 1.0}}`
   - `verifier/results.json`: **`42 / 42`** checks passed across all 8 families (`F1`–`F8`) in **`35.96 s`** (`16.7×` timeout margin vs `600.0 s`).
   - **Pooled Oracle Headroom** (all 5 continuous metrics exceed `>= 15%` fair headroom):
     - Source: `0.1788 <= 0.214` (**`+16.5%`**)
     - Volume: `0.2447 <= 0.314` (**`+22.1%`**)
     - Structure: `0.1917 <= 0.234` (**`+18.1%`**)
     - Active: `0.1694 <= 0.215` (**`+21.2%`**)
     - Quiet: `0.0303 <= 0.0386` (**`+21.4%`**)
   - All 4 regimes (`F4`–`F7`, 27 subjects each = 108 subjects total) clear every per-regime bound with `+13.7%` to `+34.7%` headroom.
2. **Nop Job** (`synth/b-verify-jobs/bme-271-journalofneu-spec2volcamu-net-a-sp-nop/bme-271-journalofneu-spec2volcam__qG7SupL`):
   - `verifier/reward.txt` = **`0.0`**
   - `result.json`: `agent_info.name = "nop"`, `exception_info = null`, `verifier_result = {"rewards": {"reward": 0.0}}`
   - `verifier/results.json`: `3 / 4` passed, failed cleanly on `NotImplementedError` in `restore`.

---

## 6. Ground-Truth Spot-Check (`tests/grade.py` vs `environment/CONTRACT.md`)

1. **Cap Displacement & Spectral Shift (`grade.py` L784–787 vs `CONTRACT.md` L35–42)**:
   - Verified `L_eff = (1 - abs_d) * lead + abs_d * np.roll(lead, sgn_d, axis=0)` evaluates `lead[(e - sign(d)) mod 16, r]` identically for both signs of `d`; `S_eff` shifts unit-peak Gaussians in bin coordinates with no wrapping or renormalization; parameter ranges stay strictly within `[-1, 1]` and `[-1.25, 1.25]`.
2. **Vascular Coupling, Drainage Conservation & Schedule (`grade.py` L723–762, L1111–1121 vs `CONTRACT.md` L62–83)**:
   - Verified float32 `features(A, spectra)` followed by float64 `load`, sigmoidal `gain`, `reactivity = 1 ± q`, biphasic Gaussian `W` at lags `25 - 2t`, simultaneous single-step neighbor drainage preserving `sum_r C[n,r] == sum_r D[n,r]` prior to `min(1, 3.8 / max(|C|))` scaling, and balanced `H in {3..8}` + `3 × 9` `k`-band schedule per regime.
3. **SSIM Box Moments, Active Percentile & Equality Bounds (`grade.py` L893–947, L1138–1160 vs `CONTRACT.md` L80–97)**:
   - Verified 3×3×3 zero-padded box average (`/27`), raw-moment population variance/covariance with constants `0.01` and `0.03`, zero-based linear percentile interpolation at `0.9 * (count - 1)` with inclusive ties (`>=`), quiet mask `|B| <= 0.04`, exact float64 `<=` boundary checks, and `instrument.py` SHA-256 (`f409329d...`) + enclosing AST enforcement.

---

## Verdict

All Mandatory Fast-Convergence Hard-Reject gates pass cleanly with **0 defects** and **score = 96 / 100**. Approved as **`ready_for_luna`**.
