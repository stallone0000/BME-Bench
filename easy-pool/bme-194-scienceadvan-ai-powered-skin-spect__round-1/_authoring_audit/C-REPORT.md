# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-194-scienceadvan-ai-powered-skin-spect` (Round 1)

**Verdict**: `ready_for_luna`  
**Score**: **96 / 100**  
**Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — **PASS**

| Item | Requirement | Observed | Status |
|---|---|---|---|
| Publication Year | `pub_year in (2025, 2026)` | `2025` (`Science Advances` 11(29), `eadw1968`, DOI `10.1126/sciadv.adw1968`) | PASS |
| Full-Text `paper.txt` | Exists on disk, `>= 14,000` chars | Exists (symlink to prefetched), `78,934` bytes | PASS |
| Full-Text `paper.pdf` | Exists on disk, valid PDF | Exists (symlink to prefetched), valid PDF 1.7, `33` pages (`31,769,639` bytes) | PASS |
| `PROVENANCE.md` Mapping | Concrete Paper Sections/Algorithms → Upstream Files | Maps Methods pp. 10–13, Results pp. 4–5, Figs. 2–5 & S1–S6 to 9 upstream files + `frozen.bin` extraction SHA-256 (`406d8ddb...8a3220`) + clear Round 1 synthetic extension boundary | PASS |
| Official Repo `upstream-repo/` | Exists with exact `head_sha` | `git rev-parse HEAD` = `eb1498abd13aa8ec31cc4bff036e99273739b4a1` == `seed_spec.json` `head_sha`; cited upstream files verified on disk | PASS |
| Critical-Path Integration | Substantive upstream code on critical path; `standalone-bypass == 0.0` | `hsi.py`, `DataPath.py`, `run_parameter_images.py`, `imaging.py`, and `frozen.bin` adapted from `htc`; SHA-256 + AST verification enforces execution through them (`standalone-bypass` verified `0.0`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

- **Full-Tree Scan (`tasks/bme-194-scienceadvan-ai-powered-skin-spect/**`)**:
  - **0** matches for paper title, author surnames, venue (`Science Advances` / `sciadv`), DOI (`10.1126/sciadv.adw1968`), arXiv/bioRxiv IDs (`2408.09873`), GitHub/GitLab/S3 URLs, or clinical `sepsis` framing across `instruction.md`, `environment/**`, `solution/**`, `tests/**`, and `environment/frozen.bin` (confirmed via `strings -n 10` — raw float32 weights only, no metadata/paths).
  - Retained MIT copyright header (`2022 Division of Intelligent Medical Systems, DKFZ`) in `LICENSE` / vendored `.py` files and upstream decoder API names (`tivita_wavelengths`, `read_tivita_hsi`, `read_tivita_dark`) are standard open-source license/symbol retentions and do not leak the 2025 paper or repository URL.
- **Infrastructure / Local Environment Scan**:
  - **0** matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Public Handoff Integrity & `task.toml`**:
  - All 12 public file SHA-256 digests match `PUBLIC-HANDOFF.md` verbatim.
  - `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Gate — **PASS**

- **Authentic Biomedical Engineering Computation**: Genuine coupled biomedical-optics front-end inverse problem directly integrated into the upstream TIVITA hyperspectral palm-imaging stack:
  - Big-endian 100-band (500–1000 nm) push-broom cube/dark decoding (`hsi.py`),
  - White/dark calibration, oversaturation flags (`> 1000`), and robust specimen illumination estimation disentangling a shared pickoff colour bias `b[x] * modes[:, 4]` across 3 monitor strips (`DataPath.py`),
  - Coupled bidirectional acquisition inversion through return vertical line motion `d[x]` (with noisy/biased tracker), distinct forward/return 5-tap chromatic line-mixing PSFs (`psf`, `back_psf`), wavelength-dependent detector charge retention (`retention`, `turn`) across turnaround, and closed-system haemoglobin conservation (`Ht = P2 + P3` fixed, unidirectional deoxygenation `D >= 0`) under heteroscedastic read noise, impulses, 10-bit ADC quantization, and saturated channel blocks (`run_parameter_images.py`),
  - Endpoint masked L1-normalized `224×224` bilinear resampling evaluated through the frozen upstream 100-band `resnest14d` encoder (`imaging.py` + `frozen.bin`).
- **Container & Resource Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1` and 2-thread BLAS/OMP/MKL/Torch pins, runs 100% offline deterministically (`max_diff = 0.000e+00`), and peaks at `258.64 MiB` RSS (`8.4%` of `3072 MiB` budget).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Gate — **PASS**

- **Anti-Shortcut & Fairness**: Strongly coupled non-convex spatio-spectral-temporal inverse problem with 6 joint accuracy metrics (including deep encoder feature/logit fidelity) and strict pointwise conservation constraints. `environment/CONTRACT.md` specifies every coordinate convention, forward equation, hard invariant, metric formula, and threshold cleanly without leaking solver recipes.
- **Oracle Cleanliness (`solution/solve.sh`, `solution/inverse.py`, `solution/scan.c`)**: Clean coupled MAP solver (robust IRLS lamp regression + persistence/6-component spectral initialization + compiled C forward/adjoint operator through motion interpolation, forward/return 5-tap PSFs, illumination, and detector persistence recurrence under Geman-McClure continuation loss with directional spatial and motion priors + exact mass-conserving projection). Zero `/tests/` access, zero cheating.
- **Oracle Headroom (Role B Hidden Suite, 6 regimes × 12 pairs = 72 pairs)**:
  - Pooled headroom: `+16.3%` (`Gain`), `+29.6%` (`Spectrum`), `+40.6%` (`Oxygen`), `+36.6%` (`Exchange`), `+45.6%` (`Detail`), `+22.8%` (`Response`) — all `>= 15%`, with both binding axes (`Gain`, `Response`) cleanly in the `16%–23%` sweet spot.
  - Worst-regime headroom: `+20.8%` (`Gain`, R5), `+49.2%` (`Spectrum`, R1), `+45.3%` (`Oxygen`, R1), `+33.9%` (`Exchange`, R5), `+56.9%` (`Detail`, R1), `+43.6%` (`Response`, R1) — every local metric in every regime exceeds `20%` headroom.
- **Wrong-Control & Round-0 Winner Discrimination**:
  - Role B (`B-REPORT.md`, `b-controls/run_controls.py`, `b-controls/controls_summary.json`):
    - `1_nop`: `0.0` (`4/7`, fails AST non-trivial body checks for both entry points).
    - `2_standalone_bypass`: `0.0` (`3/7`, fails `process.py` SHA-256 + AST checks).
    - `3_decoupled_naive`: `0.0` (`18/60`, fails all 36 local regime checks + all 6 pooled SLAs).
    - `4_strong_competent_baseline`: Inspected `CTRL4_HELPER` directly in `b-controls/run_controls.py` — confirmed genuine, bug-free classical 2-step solver (strip-median + Huber IRLS onto `modes`, vertical-median spike/1023 cleaning, exact direct IIR unpersistence, `orth(basis)` pickoff-bias projection, per-band Tikhonov 5-tap PSF deconvolution, 1D stationary-subspace motion alignment with tracker prior, per-pixel heteroscedastic WLS with exact `Ht` conservation and `D >= 0`). Passes all 18 integrity/resource/invariance/hard-constraint checks (`18/60`) and cleanly fails all 6 hidden regimes and all 6 pooled SLAs (`2.6×`–`8.1×` over limits).
  - Round 0 Winning Strategy (`a-controls/r0_winner/`, replayed from `HARBOR-SOL62M-R0.json`): Verified `0.0` in `A-REPORT.md` (`8/52`, failing all 6 regimes, all 6 pooled metrics, and hard balance constraints). Direct code inspection of `a-controls/r0_winner/reconstruction.py` confirms it ignores pickoff bias, persistence, `back_psf`, `times`, `track`, and haemoglobin conservation (`E = A + D(0,0,-1,1,0)`), guaranteeing `0.0` (`hard_constraints` failure on all 72 pairs) against Role B's verifier as well.

---

## 5. Native Harbor 0.28.0 Receipts Verification — **PASS**

Verified Role B's native Harbor 0.28.0 artifacts directly on disk (all task file mtimes strictly predate the Harbor runs; identical `task_checksum = b1982ab27e3560d9837fedfa3d9f2cabfbea33c21c74bae3f41676660025d2f4`):

- **Oracle (`synth/b-verify-jobs/bme-194-scienceadvan-ai-powered-skin-spect-oracle/bme-194-scienceadvan-ai-powered__RzbGfef/`)**:
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `reward_valid: true`, `agent_info.name: "oracle"`
  - `verifier/results.json`: `60/60` passed, `0` failed across all 11 families (`integrity` 12/12, `execution_and_resources` 4/4, `hard_constraints` 1/1, `invariance_and_determinism` 1/1 with `max_diff_G = max_diff_P = 0.000e+00`, 6 regimes 36/36, `pooled_sla` 6/6). Runtime: `35.068 s` full driver (`12.0×` vs `420 s`), `1.259 s` reversed run (`71.5×` vs `90 s`), `89.21 s` total verify (`6.7×` vs `600 s`), peak RSS `258.64 MiB`.
- **Nop (`synth/b-verify-jobs/bme-194-scienceadvan-ai-powered-skin-spect-nop/bme-194-scienceadvan-ai-powered__o6zMsUm/`)**:
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `reward_valid: true`, `agent_info.name: "nop"`
  - `verifier/results.json`: `4/7` passed (`pre_hash_*` 4/4 pass; `ast_DataPath`, `ast_run_parameter_images`, and `full_run_skipped` fail cleanly).

---

## 6. Ground-Truth Spot-Checks (`tests/grade.py` vs `environment/CONTRACT.md`) — **PASS**

1. **Integrity & Binary Encoding Parity**: `EXPECTED_FILE_HASHES` and starter AST sources in `tests/grade.py` match `environment/{process.py,hsi.py,imaging.py,frozen.bin,DataPath.py,run_parameter_images.py}` byte-for-byte. `write_sample` writes `(W, 2H, 100)` big-endian `>f4` with reversed stacked rows and `(2H, 100)` `>f8` dark frames, matching `hsi.read_tivita_hsi` / `read_tivita_dark` exactly.
2. **Forward Coupled Sensor Model**: Verified `forward_simulate` and `generate_sample` against `CONTRACT.md` — `H in [32, 36]`, `W in [36, 40]`, `log G` in `col(modes)`, `log witness = log G + b*modes[:,4] + noise + faults`, linear reflectance interpolation at `y + d[x]` with endpoint replication, 5-tap `psf`/`back_psf` with `clip(x+j-2, 0, W-1)`, forward `x=0..W-1` → `C *= turn` → return `x=W-1..0` persistence recurrence, `np.rint` rounding + `[0, 1023]` clipping + `1023` defect blocks. Exact match.
3. **Hard Invariants, Metric Formulas & Ceilings**: Verified `load_and_validate_outputs` (`G in [0.4, 2.5]`, `P in [0, 1]`, `Ht in [0.1, 1]`, `|d0|, |d1|, |d4|, |d2+d3|, d2, -d3 <= 1e-7` everywhere) and `score_pair` (all 6 metrics including pooled rightward/downward `Detail` increments and two-endpoint `ImageModel().eval()` `Response` with `(64, 16, 4, 1)/85` weights and `0.02 * logit_rms`). All 6 `LIMITS_POOLED` and 6 `LIMITS_LOCAL` values match `CONTRACT.md` to every decimal place with inclusive `<=` comparisons.

---

## 7. Conclusion

Zero real defects found. Paper/repo grounding, biomedical systems authenticity, anonymity, fairness, headroom, competent-baseline & Round-0-winner failure, ground-truth parity, and native Harbor 0.28.0 receipts are all independently verified. **Approved: `ready_for_luna` (score 96/100).**
