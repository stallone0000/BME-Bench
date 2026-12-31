# Role C Independent Quality, Real-Systems & Anonymity Audit — `bme-282-miccai-samed-2-selective-memory-en`

**Verdict:** `ready_for_luna`  
**Score:** `95 / 100`  
**Defects:** `0`

---

## 1. Paper & Official Upstream Repository Verification (Iron Law)

| Check | Evidence | Status |
|---|---|---|
| Publication year (`2025–2026`) | `seed_spec.json`: `pub_year = 2025` (MICCAI 2025, `SAMed-2: Selective Memory Enhanced Medical Segment Anything Model`) | **PASS** |
| Local `paper.pdf` valid | Symlink resolves to PDF v1.5, 11 pages, `6,709,762` bytes | **PASS** |
| Local `paper.txt` full text (`>= 14,000` chars) | Symlink resolves to `25,983` characters (`26,142` bytes), full paper text verified | **PASS** |
| `PROVENANCE.md` mapping | Maps Paper §3.1/Fig 1, §3.2 (1)–(2), §3.3 (3)–(5), §3.3 (6)–(7), and §4.1–4.5 to `sam2/function.py`, `sam2/modeling/backbones/hieradet.py`, `sam2/modeling/sam2_utils.py`, `sam2/dataset.py`, and `main.py` | **PASS** |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` == `6938fa39cee9a43b43da9d771b00388209f558cf` (`https://github.com/zhilingyan/medical-sam-bench`), matching `seed_spec.json` | **PASS** |
| Critical-path upstream source integration | Directly diffed `environment/adapter.py` against `upstream-repo/sam2/modeling/backbones/hieradet.py:36-79` (`TemporalAdapter` 3D conv block preserved verbatim) and `environment/bank.py` against `upstream-repo/sam2/modeling/sam2_utils.py:92-195` (`select_memory_by_similarity_and_iou` & `update_memory_bank` preserved with hook extensions). Instrumented probe verifies `33` `TemporalAdapter.forward`, `32` `select_memory_by_similarity_and_iou`, and `33` `update_memory_bank` calls per 33-frame study. `02_standalone_bypass` scores `0.0` at `F0`. | **PASS** |

---

## 2. Day-1 Anonymity & Hygiene Check

Full recursive case-insensitive scan across `tasks/bme-282-miccai-samed-2-selective-memory-en/` (including `instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):

- **Zero provenance leaks:** No paper title (`SAMed-2`), author names, venue (`MICCAI`), DOI, arXiv/bioRxiv ID (`2507.03698`), repo name (`medical-sam-bench`), GitHub/GitLab URL, or upstream internal module names (`hieradet`, `sam2`).
- **Required license notices retained cleanly:** `environment/LICENSE` (Apache 2.0) and the standard Meta Platforms copyright header on `adapter.py`/`bank.py` are preserved without leaking the 2025 paper identity.
- **Zero host/environment leaks:** No local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` metadata:** `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, and **no** `[verifier.environment]`.
- **Integrity & cleanliness:** Zero symlinks or dotfiles inside `tasks/bme-282-miccai-samed-2-selective-memory-en/`; `tests/ref/{adapter.py,bank.py,stream.py}` are byte-identical to `environment/`; all 9 public SHA-256 digests match `PUBLIC-HANDOFF.md`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Container & Runtime:** `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1`, and requires zero network access or downloads. Runs deterministically on CPU (`gpus = 0`, `OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2`, `torch.set_num_threads(1)` inside `stream.py`). Peak RSS verified at `562.2 MiB` (`<= 3 GiB` budget).
- **Authentic Biomedical Engineering Computation:** Short-axis cardiac cine MR left-ventricular endocardial/epicardial polar wall tracking (`48` angles × `48` mm radial samples, `33` frames at `50 ms`) with authentic cardiac biomechanics and MR acquisition physics: periodic LV contraction with regional hypokinesis/phase lag, intracavitary papillary occlusion, heterogeneous exterior RV/lung/fat contrast polarity, secondary bright epicardial/pericardial interface, center motion drift, slice migration, localized signal dropout, unclipped spatial coil-gain shading, radial/angular PSF blur, phase-encoding motion ghosts, Rician magnitude noise, and correlated biased proposals. Executes strictly through the upstream PyTorch `TemporalAdapter` and bounded 8-slot / top-3 selective memory bank under one-frame-at-a-time zero-lookahead streaming.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Checks

### 4.1 Contract-to-Verifier Spot-Checks (`environment/CONTRACT.md` vs `tests/verify.py` & `tests/phantom.py`)
1. **Hard Geometry (`verify.py:92-108`):** Promotes `float32` outputs to `float64` across all `33` frames (including frame 0 prompt) and enforces `radius in [4.0, 43.0]`, `outer - inner >= 2.0`, and circular angular jump `|roll(c, -1, axis=2) - c| <= 4.0` with zero tolerance. All 5 adversarial edge studies (`E0`–`E4`) keep frame 0 strictly valid (`E3` prompt has `r_in in [7.0, 8.0]`, `thick = 3.0`, `jump < 0.07`). **Exact match.**
2. **Exact Sector Metrics & Ceilings (`verify.py:111-147`):** Verified `S(z) = (pi/48) * sum(z)`, `C = S(a^2)`, `W = S(b^2 - a^2)`, `I = S(max(0, min(b^2, y^2) - max(a^2, x^2)))`, `wall_dice = 1 - 2I/(W + W*)`, `tail_mm = mean(top-10 of 96 |p - g|)`, `cavity_area = |C/C* - 1|`, `wall_area = |W/W* - 1|`, and `motion_mm = mean(|(p[t]-p[t-1]) - (g[t]-g[t-1])|)` using float32 prompt at `t=0` vs float64 `g[0]`. Regime aggregation (`320` frames/regime) and unweighted 12-regime pooled average match `CONTRACT.md`, and all 15 ceilings (`CEIL_POOLED`, `CEIL_R0_10`, `CEIL_R11`) match verbatim. **Exact match.**
3. **Hook Purity, Input Immutability & Anti-Bypass (`verify.py:242-360`):** Copies only `/workspace/adapter.py` and `/workspace/bank.py` alongside pristine `tests/ref/stream.py` into a clean temp dir; verifies fixed source outside `# BEGIN EDIT`/`# END EDIT`; streams 1 frame at a time over stdin/stdout (zero lookahead); interleaves `Study A (t=12) -> Study B (t=15) -> Study B (t=12) -> Study A (t=12)` inside `torch.inference_mode()` checking exact output determinism and zero in-place input mutation. **Exact match.**
4. **No Recipe Leak / No Oracle Cheating:** `CONTRACT.md` specifies physics, coordinates, interfaces, and metrics without leaking the solver recipe (variable projection, Schur complement, asymmetric IRLS, circular Lipschitz cone projection). `solution/solve.sh` only splices `adapter.inc` and `bank.inc` into `# BEGIN EDIT`/`# END EDIT`; neither file performs file I/O or accesses `/tests/`.

### 4.2 Discrimination & Fair Headroom
- **Oracle Headroom (Role B Unseen Seed `20261231`):** All 5 pooled metrics clear ceilings with `16.43%`–`29.85%` headroom (`wall_dice +26.78%`, `tail_mm +28.10%`, `cavity_area +16.43%`, `wall_area +29.85%`, `motion_mm +21.44%`), and all 60 per-regime checks clear with `>= 17.6%` headroom (all `>= 15%`).
- **Wrong-Control Matrix (`b-controls/results/`):** All 5 controls fail `reward = 0.0` (`01_nop` `3/89`, `02_standalone_bypass` `1/3`, `03_decoupled_static` `24/89`, `04_strong_competent_baseline` `24/89`, and `05_strong_profile_phase_baseline` `40/89`). Direct inspection of `05_strong_profile_phase_baseline.sh` confirms it is a clean, bug-free classical tracker (phase-aware rank/eviction, constant-velocity + phase-matched prior, scale-invariant bidirectional subpixel edge detection, circular Fourier smoothing, exact geometry projection) that passes `F0`–`F2` and fails decisively across all 5 quantitative families (`F3`–`F7`) and all 5 pooled metrics (`61%`–`135%` above ceilings).

---

## 5. Verified Native Harbor 0.28.0 Receipts

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-282-miccai-samed-2-selective-memory-en-{oracle,nop}` (both executed at `18:00–18:01 +0800`, strictly after the latest task/test edit at `17:56:57 +0800`):

| Job | Trial Dir | `reward.txt` | `exception_info` | Cases | Families | Elapsed |
|---|---|---:|---|---:|---|---:|
| `oracle` | `bme-282-miccai-samed-2-selective__dC9VVg9` | **`1.0`** | `null` | `89 / 89` | `F0`–`F7` (`8/8` PASS) | `47.011 s` (`12.76×` margin) |
| `nop` | `bme-282-miccai-samed-2-selective__o4U8QcQ` | **`0.0`** | `null` | `3 / 89` | `F0`–`F7` (`0/8` PASS) | `17.506 s` |

---

## 6. Conclusion

All hard-reject gates pass with zero defects. Approved as `ready_for_luna` (`score = 95`).
