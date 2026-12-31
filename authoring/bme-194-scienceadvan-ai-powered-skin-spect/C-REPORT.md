# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-194-scienceadvan-ai-powered-skin-spect` (Round 2)

**Verdict**: `ready_for_luna`  
**Score**: **97 / 100**  
**Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — **PASS**

| Item | Requirement | Observed | Status |
|---|---|---|---|
| Publication Year | `pub_year in (2025, 2026)` | `2025` (`Science Advances` 11(29), `eadw1968`, DOI `10.1126/sciadv.adw1968`) | PASS |
| Full-Text `paper.txt` | Exists on disk, `>= 14,000` chars | Exists (symlink to prefetched), `78,934` bytes | PASS |
| Full-Text `paper.pdf` | Exists on disk, valid PDF | Exists (symlink to prefetched), valid PDF 1.7, `33` pages (`31M`) | PASS |
| `PROVENANCE.md` Mapping | Concrete Paper Sections/Algorithms -> Upstream Repo Files | Maps Methods pp. 10–13, Results pp. 4–5, Figs. 2–5, S1–S6, Table S1 to 10 verified upstream files + frozen weight extraction (`406d8ddb953dbe7793119e2405d45d847f3edae78340c3fa679dd4b4548a3220`) + explicit Round 1 and Round 2 synthetic stressor boundaries | PASS |
| Official Repo `upstream-repo/` | Exists with exact `head_sha` | `git rev-parse HEAD` = `eb1498abd13aa8ec31cc4bff036e99273739b4a1` == `seed_spec.json` `head_sha`; all 10 cited upstream files confirmed present on disk | PASS |
| Critical-Path Integration | Substantive upstream code on critical path; `standalone-bypass == 0.0` | `hsi.py`, `DataPath.py`, `run_parameter_images.py`, `imaging.py`, and `frozen.bin` adapted from `imsy-dkfz/htc`; pre/post SHA-256 + AST verification enforces execution through them (`ctrl2_standalone_bypass == 0.0`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

- **Full Task Tree Scan (`tasks/bme-194-scienceadvan-ai-powered-skin-spect/**`)**:
  - **0** matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), or any `http://` / `https://` URLs across the entire task directory.
  - **0** matches for paper title, author surnames, venue (`Science Advances` / `sciadv`), DOI (`10.1126/sciadv.adw1968`), arXiv/bioRxiv IDs (`2408.09873`), GitHub/GitLab URLs, or clinical `sepsis` framing across `instruction.md`, `environment/**`, and `task.toml`.
  - `environment/frozen.bin` scanned with `strings` — contains raw weight bytes only, zero metadata, checkpoint paths, URLs, or identifiers.
  - Retained MIT license/SPDX headers (`2022 Division of Intelligent Medical Systems, DKFZ`) in `environment/LICENSE` and vendored `.py` files plus upstream TIVITA loader symbol names (`tivita_wavelengths`, `read_tivita_hsi`, `read_tivita_dark`) are standard MIT notice retentions and do not leak the 2025 paper or repository URL.
- **Public Handoff & `task.toml` Verification**:
  - All 12 public files in `tasks/bme-194-scienceadvan-ai-powered-skin-spect/` match the SHA-256 checksums in `PUBLIC-HANDOFF.md` byte-for-byte.
  - `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, `verifier.timeout_sec = 1440.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Gate — **PASS**

- **Authentic Biomedical Engineering Computation**: End-to-end coupled biomedical-optics inverse problem integrated directly into the upstream hyperspectral palm-imaging pipeline:
  - Big-endian 100-band (500–1000 nm) push-broom cube and dark-frame decoding (`hsi.py`),
  - White/dark calibration, oversaturation flags (`> 1000`), and 3-strip monitor fusion disentangling a shared pickoff colour bias `b[x] * modes[:, 4]` under spikes and single-strip fault blocks (`DataPath.py`),
  - Coupled split-arm (`k < 46` vs `k >= 46` offset `offset[n, x]`) bidirectional line-scan inversion across return translation/stretch (`d[x]`, `a[x]`) with noisy/biased tracker blocks (`track`, `strain`), downstream return filter drift `exp(q[x] * filter[k])` (`pilot`), asymmetric 5-tap chromatic inter-column PSFs (`psf`, `back_psf`), coupled dual detector memory across turnaround (per-band charge persistence `C` via `retention`/`turn` and saturable cross-band delayed-light reservoir `Z` driven by short-wave flux `m/(1+m/400)` via `glow`/`lag`/`survival`), and dose-dependent exponential deoxygenation `O(t) = A2 * (E2/A2) ** (t ** power)` conserving total haemoglobin `Ht = P2 + P3` under read noise, impulses, 10-bit quantization, and `1023` channel defect blocks (`run_parameter_images.py`),
  - Native masked L1-normalized `224x224` bilinear resampling evaluated through the frozen upstream 100-band `resnest14d` encoder (`imaging.py` + `frozen.bin`).
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64` (verified present locally), keeps default root user, pins 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and runs 100% offline deterministically (`max_abs_diff_gain = 0.0`, `max_abs_diff_coeff = 0.0`).
  - Peak RSS `755.91 MiB` (`24.6%` of `3072 MiB` budget), `max_children = 0`, `cpu_ratio = 1.00`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Gate — **PASS**

- **Anti-Shortcut & Fairness**: High-dimensional coupled nonlinear spatio-spectral-temporal inverse problem evaluated simultaneously across 6 accuracy metrics (including deep encoder feature/logit fidelity) and 4 withheld stress regimes (96 pairs total) plus whole-field conservation invariants. `instruction.md` and `environment/CONTRACT.md` specify every forward equation, coordinate convention, hard constraint, metric formula, and all 30 acceptance ceilings unambiguously without leaking solver recipes.
- **Oracle Cleanliness (`solution/solve.sh`, `solution/inverse.py`, `solution/scan.c`)**: Genuine coupled MAP reconstruction (robust IRLS witness regression + de-memory/6-component spectral initialization + compiled C forward/adjoint through split-arm offsets, return warp, 5-tap PSFs, filter drift, charge persistence, and saturable delayed light under Geman-McClure continuation via L-BFGS-B + exact haemoglobin-conserving endpoint projection). Zero `/tests/` references, zero cheating.
- **Oracle Headroom (Role B Hidden Suite — 4 Regimes × 24 Pairs = 96 Pairs)**:
  - Pooled headroom: `+18.7%` (`Gain`), `+44.6%` (`Spectrum`), `+38.9%` (`Oxygen`), `+53.5%` (`Exchange`), `+32.8%` (`Detail`), `+47.6%` (`Response`).
  - Minimum headroom across all 30 local + pooled metrics: **`+18.25%`** (`turnaround_gain`: `0.000850 <= 0.001040`). All 5 binding `Gain` ceilings sit cleanly in `18.2%–21.1%` (`>= 15%`), and all 25 remaining metrics sit in `31.3%–58.5%`.
- **Discrimination Controls & Round-1 Winner Rejection (`b-controls/r2/r2_controls_summary.json`, `B-REPORT.md`)**:
  - `ctrl1_nop`: `0.0` (`1/3`, fails AST non-trivial body checks on `estimate_gain` and `recover`).
  - `ctrl2_standalone_bypass`: `0.0` (`2/3`, caught by AST integrity check on `DataPath.py`).
  - `ctrl3_decoupled_naive`: `0.0` (`15/45`, fails all 30/30 regime & pooled limits).
  - `ctrl4_strong_competent_baseline`: Directly inspected `b-controls/r2/ctrl4_strong_competent_baseline/helper_strong.py` — confirmed genuine, bug-free 2-stage decoupled Round-2 solver (Cauchy IRLS witness regression, specimen `b` orthogonal projection, median defect cleaning, exact `C`/`Z` de-memory recurrence, per-band Tikhonov 5-tap PSF deconvolution, split-arm + return inverse warp using `track`/`strain`/`pilot`, pixelwise chromophore inversion, and exact exponential deoxygenation endpoint extrapolation). Passes all 15 structural/invariant checks (`15/45`) and cleanly fails all 30/30 regime & pooled limits across all 4 regimes.
  - `ctrl5_r1_winner`: Archived Round-1 winning agent strategy (`HARBOR-SOL62M-R1.json` -> `a-controls/r1_winner`) verified `0.0` (`15/45`, failing all 30/30 regime & pooled limits across all 4 regimes).

---

## 5. Verified Native Harbor 0.28.0 Receipts — **PASS**

Inspected Role B's native Harbor 0.28.0 artifacts directly on disk. All task file mtimes (`<= 2026-12-30 19:09:03`) strictly predate both Harbor runs (`19:12:06` and `19:12:34`), and both share identical `task_checksum = a57d80f770cb7491d1499f74d86d532681c402cb3323f310ed75be5b9916d926`:

- **Oracle (`synth/b-verify-jobs/bme-194-scienceadvan-ai-powered-skin-spect-oracle/bme-194-scienceadvan-ai-powered__cZ6FnMk/`)**:
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `reward_valid: true`, `agent_info.name: "oracle"`
  - `verifier/results.json`: `45/45` passed, `0` failed across all 8 families (`integrity_and_anti_bypass` 6/6, `reproducibility_and_invariance` 2/2 with `max_gain_diff = max_coeff_diff = 0.0`, `physical_and_conservation_invariants` 7/7, 4 regimes 24/24, `pooled_accuracy_and_encoder` 6/6).
  - Runtime: main 96-pair driver `93.14 s` (`10.3x` vs `960 s`), repro 2-pair run `1.98 s` (`45.5x` vs `90 s`), total verify `164.06 s` (`8.78x` vs `1440.0 s` timeout), peak RSS `755.91 MiB`.
- **Nop (`synth/b-verify-jobs/bme-194-scienceadvan-ai-powered-skin-spect-nop/bme-194-scienceadvan-ai-powered__FiCoZKZ/`)**:
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `reward_valid: true`, `agent_info.name: "nop"`
  - `verifier/results.json`: `1/3` passed (`static_fixed_files_pre` passed; `ast_contract_DataPath` and `ast_contract_ParameterImages` failed cleanly).

---

## 6. Ground-Truth Spot-Checks (`tests/verify.py` vs `environment/CONTRACT.md`) — **PASS**

1. **Split-Arm Offsets & Return Deformation (`verify.py:421-427`)**: `r = y + offset[n, x] * (k >= 46)`, `v = r + n * (d[x] + a[x] * (2r/(H-1) - 1))`, clipped to `[0, H-1]` only after computing `v` (not `r`), with linear row interpolation and guaranteed positive slope (`1 + 2*(-1.8)/31 = 0.884 > 0`). Exact match to `CONTRACT.md`.
2. **Dual Memory Recurrence & Turnaround (`verify.py:441-458`)**: Forward sweep `x = 0..W-1`, single turnaround scaling (`C *= turn`, `Z *= survival`), return sweep `x = W-1..0`; each visit uses pre-visit `Z` for `C` before updating `Z = lag * Z + (1 - lag) * m / (1 + m / 400)` from short-wave `k = 0..45` mean flux `m`. Exact match to `CONTRACT.md`.
3. **Exponential Deoxygenation, Hard Invariants & All 30 Acceptance Ceilings (`verify.py:88-129, 409-419, 782-825, 1085-1155`)**: `u(t) = t ** power`, `O(t) = A2 * (E2/A2) ** u(t)`, `Ht` conservation and `<= 1e-7` tolerances checked over the entire field, all 6 metric definitions (including pooled rightward/downward `Detail` edges and 2-endpoint `ImageModel().eval()` `Response` with `(64, 16, 4, 1)/85` feature weights + `0.02 * logit_rms`), and all 30 numbers in `ACCEPTANCE` match `CONTRACT.md` to every decimal place with inclusive `<=` comparisons.
4. **Integrity Hashes & AST Guards (`verify.py:25-86`)**: All 4 `FIXED_FILE_HASHES` and both starter AST templates (`REF_DATAPATH_SRC`, `REF_PARAM_SRC`) match `environment/` verbatim.

---

## 7. Conclusion

Zero real defects found. Full-text 2025 paper/repo grounding, biomedical-optics systems authenticity, anonymity, fairness, `>= 18.2%` headroom across all 30 ceilings, strong competent baseline and Round-1 winner failure (`0.0`), ground-truth contract parity, and native Harbor 0.28.0 receipts (`oracle=1.0`, `nop=0.0`) are all independently verified. **Approved: `ready_for_luna` (score 97/100).**
