# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-325-miccai-revisiting-integration-of-i`

**Audit Verdict**: **`ready_for_luna`**
**Overall Score**: **`96 / 100`**
**Real Defects**: **0**
**Subdomain / Stack**: `T11_BHI` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 cores, 4096 MiB container / 3072 MiB grader+worker RSS budget)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication Year ∈ {2025, 2026} | `seed_spec.json` (`pub_year = 2026`), `paper.txt` (`arXiv:2602.23833v3`, 7 Oct 2026, MICCAI 2026 per seed) | PASS |
| Full-Text `paper.txt` (>= 14,000 chars) | `authoring/.../paper.txt` exists (symlink to prefetched original), **25,344 bytes**, matches title/authors/repo URL | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` exists (symlink to prefetched original), **1.3 MB**, valid `%PDF-1.7` document | PASS |
| `PROVENANCE.md` Section→Code Map | Maps §§2.1–2.3, §§3–5, Figs. 1–2, Tables 1–4, and unnumbered sparse-modulation & reciprocal cross-attention equations to exact upstream files (`IMC/network04.py`, `IMC/nn/sparse_metadata_encoder.py`, `IMC/nn/multi_task_head.py`, `IMC/net4_duke/train.py`, etc.) | PASS |
| Official `upstream-repo/` + exact `head_sha` | `git rev-parse HEAD` = `b8d4fe8ba386e380979db5139834624bdb44b189` (matches `seed_spec.json` & `PROVENANCE.md`); remote = `https://github.com/matthiaslen/img-meta-cls` | PASS |
| Substantive Upstream Source Integration | Independently re-ran AST parity check (`source-audit.py`): all 6 extracted PyTorch classes (`SliceFeatureFusion`, `BiDirectionalCrossModalAttentionFusionV2` in `fusion.py`; `ResidualMLP`, `ValueNetwork`, `SparseMetadataEncoder` in `dictionary.py`; `MultiTaskHead` in `heads.py`) match the pinned upstream repository ASTs verbatim (excluding docstrings and the 2 extension hooks). Executed directly on the critical path via `scanner.load()` + `scanner.recover()` and in downstream readout-drift grading; `ctrl2_bypass` verified `0.0`. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Full recursive grep over `tasks/bme-325-miccai-revisiting-integration-of-i/`**:
  - Zero occurrences of paper title, authors (`Truong`, `Dohmen`, `Lorio`, `Lenga`), venue (`MICCAI`), dataset (`Duke`), arXiv/bioRxiv/DOI IDs (`2602.23833`), GitHub/GitLab URLs (`matthiaslen`, `img-meta-cls`), or provenance references.
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
  - Only URLs present in `tasks/` are standard Apache-2.0 license URLs inside `environment/LICENSE`.
  - No task-root `README.md` or stray authoring artifacts inside `tasks/`.
- **`task.toml` hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T11_BHI"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`.
  - Confirmed zero `[verifier.environment]` blocks.

**Result**: **CLEAN (`anonymity_clean = true`)**.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit

- **Dockerfile & Container**: Uses authorized `FROM bmebench-base-neuro-signal:arm64`, preserves default `root` user, sets `WORKDIR /workspace` and `ENV PYTHONDONTWRITEBYTECODE=1`, 100% offline deterministic execution, no GPU required (`gpus = 0`).
- **Authentic BME Computation**:
  - Directly integrates the upstream Apache-2.0 PyTorch sparse metadata dictionary encoder (`SparseMetadataEncoder`) and bidirectional cross-modal attention fusion (`BiDirectionalCrossModalAttentionFusionV2`, `SliceFeatureFusion`, `MultiTaskHead`) into a calibrated 11,121-parameter 4-phase liver MRI series readout (`scanner.py` + `calibration.txt`).
  - Evaluates candidate recovery methods (`model.header.evidence` and `model.joint.assemble`) against an independent first-principles T1-weighted spoiled gradient echo (SPGR, `TR = 4 ms`, flip angles `10–16°`) liver MRI forward simulator (`tests/sim.py`) with patient relaxation variability, delayed contrast wash-in, vascular partial-volume mixing, 3D breath-hold spatial texture with inter-phase misregistration, respiratory streaks/attenuation, complex Rician magnitude noise, and contiguous Markov DICOM header-copy provenance.
  - Not a stdin/stdout JSONL puzzle (binary IPC via `worker.py` solely isolates candidate inference from verifier targets; grader directly exercises `scanner.load()` + `scanner.recover()` and evaluates downstream readout drift on the frozen neural network) and not a generic black-box `model.fit()` wrapper (zero training during grading).
- **Resource & Determinism Compliance**:
  - Peak combined RSS (`worker 810.5 MiB + grader 943.7 MiB`) = **`1754.2 MiB <= 3072 MiB`** (`57.1%` of 3 GiB ceiling).
  - Bit-identical determinism verified across repeated edge-case runs (`all-NaN`, saturated `0`/`65535`, out-of-range tags, identical-frame ties) and `B=1` vs `B=384` exam independence (`max|dh| = 0.0`, `max|dp| = 0.0`).

**Result**: **VERIFIED (`real_systems_verified = true`)**.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **No Algorithm Leakage / Non-Triviality**: `CONTRACT.md` specifies exact tensor layouts, physical acquisition envelope, output invariants, loss formulas, and SLA tables without leaking closed-form inference recipes (no mention of Markov slab message passing, texture cosine edges, Student-t potentials, or Bayes risk reweighting).
- **Discrimination Controls**: Role B evaluated 5 independent wrong controls (`ctrl1_nop`, `ctrl2_bypass`, `ctrl3_decoupled_naive`, `ctrl5_frame_logits_exact`, and `ctrl4_strong_baseline`), all scoring `0.0`. Inspected `b-controls/ctrl4_strong_baseline.sh` directly: it is a genuinely competent ~130-line solver implementing robust row-median + trimmed-column de-streaking, 2-iteration exam-level EM with anatomic z-centering, exam-wide channel-0 time-offset estimation, exact rounded-Gaussian channel-1 CDF, exact 24-permutation posterior normalization, and iterative multimodal fusion—yet fails **11/12 hidden regimes** (`regime_01..regime_11`) and 4/5 pooled axes (`routing 0.0748 > 0.0468`, `broken 0.1688 > 0.1070`, `false_ret 0.3178 > 0.2440`, `drift 0.0237 > 0.0172`) because it omits breath-hold spatial texture coupling and contiguous header-copy Markov inference.
- **`solution/solve.sh` Integrity**: Appends deterministic NumPy/SciPy graphical inference strictly below `# Extension boundary` in `dictionary.py` and `fusion.py`; never accesses `/tests/`, never modifies frozen files, and uses zero hardcoded test seeds.
- **Direct Ground-Truth Spot-Checks (`tests/grade.py` & `tests/sim.py` vs `CONTRACT.md`)**:
  1. **Integrity & Boundary Hashes**: Independently recomputed SHA-256 of all 7 frozen workspace files (`CONTRACT.md`, `LICENSE`, `calibration.txt`, `heads.py`, `scanner.py`, `smoke.py`, `worker.py`) and exact prefix lengths/hashes (`5723` bytes in `dictionary.py`, `4437` bytes in `fusion.py`) up to `    # Extension boundary` — all 9 match `grade.py` byte-for-byte.
  2. **Permutation Tie-Breaking & 5 Loss Formulas**: Verified `PERMS` in `sim.py` is strictly lexicographical (`itertools.permutations(range(4))`), `dots` uses float64 row-major dot products (`grade.py:324-325`) with `np.argmax` guaranteeing lexicographical tie-break; verified routing, broken-exam, RMS false-retention/false-rejection (conditional on `~all(isnan)`), `trust >= 0.5` retention cutoff, exam-major-then-phase stack ordering, and `[features, logits/4.0]` float64 RMS readout drift match `CONTRACT.md` verbatim.
  3. **Safety Tolerances, SLA Limits & Oracle Headroom**: Verified `validate_outputs` checks `[0,1]` with `1e-6` roundoff tolerance, exact `0.0` for all-NaN headers, and `1e-5` doubly-stochastic row/col sum tolerance (`grade.py:217-237`). Verified `LIMITS_POOLED` and per-regime limits (`regime 4`, `regimes 9 & 11`, and others) match `CONTRACT.md` verbatim. Minimum oracle headroom across all 65 continuous metrics (12 regimes × 5 + pooled × 5) is **`+17.42%`** (`regime_11` `false_retention`), with pooled binding headroom **`+22.11%`** (`>= 15%` requirement satisfied everywhere; zero flaky timing assertions, `85.4 s / 600 s` = `7.03×` timeout margin).

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

Verified file timestamps in `tasks/bme-325-miccai-revisiting-integration-of-i/` (latest mtime `2026-12-31 20:12:21 +0800`) strictly precede both Harbor 0.28.0 runs — receipts are completely fresh and untampered (no redundant re-run needed):

| Run | Harbor Job Path | `reward.txt` | `exception_info` | Checks Passed | Runtime / Peak Mem |
|---|---|---:|---|---:|---|
| **Oracle** | `synth/b-verify-jobs/bme-325-miccai-revisiting-integration-of-i-oracle/bme-325-miccai-revisiting-integr__FBM2XVX` | **`1.0`** | `null` | **19 / 19** (all 15 families) | `85.406 s` / `1754.2 MiB` |
| **NOP** | `synth/b-verify-jobs/bme-325-miccai-revisiting-integration-of-i-nop/bme-325-miccai-revisiting-integr__rkhx3rF` | **`0.0`** | `null` | **2 / 19** (only pristine/boundary) | `25.292 s` / `787.6 MiB` |

Oracle pooled performance (from verified `verifier/results.json`):
- `routing = 0.011192` (limit `0.0468`, `+76.09%`)
- `broken_exams = 0.017253` (limit `0.1070`, `+83.88%`)
- `false_retention = 0.190040` (limit `0.2440`, `+22.11%`)
- `false_rejection = 0.116207` (limit `0.1640`, `+29.14%`)
- `readout_drift = 0.011239` (limit `0.0172`, `+34.66%`)

---

## 6. Final Decision

All hard-reject gates pass cleanly with zero defects: authentic 2026 MICCAI paper & verbatim upstream PyTorch multimodal architecture integration, clean Day-1 anonymity, physically grounded 12-regime T1-SPGR liver MRI hidden verifier with fair `>= 17.42%` oracle headroom, strong baseline failure across 11/12 regimes, and fresh verified native Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`, `exception_info = null`). Approved **`ready_for_luna`** (`score = 96`).
