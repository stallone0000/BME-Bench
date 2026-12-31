# Role C Independent Audit Report — `bme-222-miccai-synthrct-scalable-condition`

- **Task ID**: `bme-222-miccai-synthrct-scalable-condition` (`T10_TDST`, `physics-robotics`)
- **Audit Round**: Round 0
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100** (0 defects)

---

## 1. Iron Law: 2025–2026 Full-Text Paper & Official Repo Grounding — PASS

| Check | Verified Evidence | Status |
|---|---|---|
| Publication year (`2025–2026`) | `seed_spec.json`: `pub_year = 2026` (arXiv:2609.08627v1, 8 Sep 2026; MIART Workshop at MICCAI 2026) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | Exists (symlink to prefetched text), **25,932 bytes** (666 lines, complete preprint) | PASS |
| Valid `paper.pdf` | Exists (symlink to prefetched PDF), valid `%PDF-1.7`, 13.1 MB, **11 `/Page` entries** matching `pdf_pages: 11` | PASS |
| `PROVENANCE.md` mapping | Explicitly maps §2.1 Eqs 1–6, Fig 1, §2.2 Eqs 7–10, §3.1–3.4 Table 1 & Figs 3–4 to `src/rctsynth/{models/modules.py, models/registration_vae.py, spatial/transform.py, utils/spatial.py, training/lightning_module.py, data/preprocess_ct.py, evaluation/registration_accuracy.py}` | PASS |
| `upstream-repo/` & exact `head_sha` | Exists; `git rev-parse HEAD` = `8113758ecc2e00982dd3aeadb9673432881d5669`, remote `https://github.com/tomasguija/synthrct`, exact match to `seed_spec.json` and `PROVENANCE.md` | PASS |
| Substantive critical-path code integration | `environment/transform.py` reproduces upstream `SpatialTransform` and `integrate_svf` (`src/rctsynth/spatial/transform.py`); `environment/fusion.py` reproduces `_build_svf_canvas` and `_refine_grouped_svf` (`src/rctsynth/models/registration_vae.py`); `environment/pipeline.py` reproduces `_sliding_slab_starts` (`src/rctsynth/utils/spatial.py`) and paired-slab assembly + pullback rendering. All protected bytes are SHA-256 verified and causally tested (`ctrl_bypass` fails `0.0` with `response_ratio=0.0`) | PASS |

---

## 2. Day-1 Anonymity & Infrastructure Hygiene — PASS

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/fusion.py`, `environment/pipeline.py`, `environment/transform.py`, `environment/smoke.py`; no task-root `README.md`):
  - Independent regex grep for `synthrct|guija|valiente|rodriguez|malpica|miccai|miart|2609.08627|arxiv|biorxiv|doi.org|github|gitlab|tomasguija|voxelmorph|rctsynth` returned **0 matches**.
  - Upstream `SpatialTransform` docstring URL to VoxelMorph was cleanly stripped from `environment/transform.py`.
- **Entire task directory** (`tasks/bme-222-miccai-synthrct-scalable-condition/`):
  - Independent regex grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
  - `tests/NOTICE` retains MIT attribution strictly inside verifier-only `tests/` (not agent-visible).
- **`task.toml`**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`.
  - No `[verifier.environment]` block; `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS

- **Dockerfile**: Uses authorized `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), copies only `*.py CONTRACT.md /workspace/`, 100% offline CPU deterministic.
- **Authentic Biomedical Computation**: Full 3-D thoracic respiratory CT diffeomorphic motion synthesis via stationary velocity fields (SVFs), 7-step scaling-and-squaring exponential integration (`integrate_svf`), trilinear CT pullback warping (`SpatialTransform` / `F.grid_sample`), half-overlap axial slab stitching (`_sliding_slab_starts`, `_build_svf_canvas`, `_refine_grouped_svf`), physical Jacobian determinant `J = det(I + du/dx)` volume-change error (`log J`), lung landmark tracking, and HU repeat-CT fidelity. Not an offline JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Memory & Runtime Budget**: Peak RSS `759.2 MiB` (`<= 3072 MiB` limit); verifier runtime `16.51 s` (`36.3×` safety margin against `600 s` timeout).
- **Oracle Integrity**: `solution/solve.sh` cleanly injects `solution/methods.py` into `Decoder` in `/workspace/fusion.py` before the protected `_build_svf_canvas` suffix; does not read `/tests/`, does not patch protected symbols, and uses a principled numerical method (iterative joint multi-slab quadratic IRLS with `integrate_svf` nonlinear endpoint correction, cosine-tapered overlap residual, robust mode projection, guided/Legendre compartment-aware smoothing, and global endpoint re-anchoring).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check — PASS

### Contract Fairness & Non-Leakage
- `CONTRACT.md` specifies exact data shapes, units (mm, HU), pullback coordinate semantics, noise/drift phenomenology, integration boundaries, and grading formulas/ceilings without leaking closed-form solver recipes. Role A's oracle (`solution/methods.py`) and Role B's independent blind solver (`b-controls/solvers.py`) solve the task via distinct numerical formulations and both pass `50/50`.
- Zero host-load microbenchmarks or wall-clock performance flakes.

### Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Static Integrity Digests (`verify_bme222.py`)**: Independently recomputed SHA-256 of `environment/pipeline.py` (`8009e3bfc1...`), `environment/transform.py` (`de17710d1d...`), and the 2,025-byte protected suffix of `environment/fusion.py` (`f89b135998...`) — exact byte-for-byte match.
2. **Physical Jacobian Determinant (`hidden_suite.py:compute_jacobian`)**: Verified exact `J = det(I + du/dx)` in float64 with centred differences (`2 * sp[b]`) in the interior and one-sided first differences (`sp[b]`) at both faces along all three axes (`d, h, w`), matching `CONTRACT.md` verbatim.
3. **Metric Definitions, Support & Ceilings (`hidden_suite.py:evaluate_prediction`, `CEILINGS`)**:
   - Landmark RMS: 75 distinct integer points sampled without replacement from `lung > 0.5`, squared Euclidean norm without `/3`, equal weight across 5 query states.
   - CT RMS & Log Volume RMS: evaluated on `M = {ct > -900.0}` using unrounded values.
   - Transition RMS: `e(d,h,w) - e(d-1,h,w)` for `range(K, D, K)` (every positive multiple of `K` below `D`), squared Euclidean norm without `/3`.
   - Inclusive ceilings (`<=`): Pooled `0.0695 / 5.8 / 0.00855 / 0.019` and per-regime `0.0845 / 7.12 / 0.0108 / 0.02747`; safeguards `|v| <= 40.0` and `0 < J < 4` on every voxel.
4. **Anti-Bypass Causal Probe (`verify_bme222.py` + `worker_bme222.py`)**: Adds a smooth sinusoidal perturbation strictly in `col(code)` and orthogonal to degree-`<=2` polynomials directly to `merged` before `predict`, requiring `cal_std > 0.05`, `cal_abs_max > 0.1`, and `response_ratio >= 0.08`. Oracle achieves `cal_std = 1.9284` and `response_ratio = 1.1939` (`ref_full = 1.25`), while `ctrl_bypass` gets `0.0` and fails cleanly.

### Discrimination Controls (`b-controls/solvers.py` & `B-REPORT.md`)
- Confirmed 11 distinct wrong and strong-competent controls all fail `reward = 0.0` across 3–15 families:
  - `ctrl_nop` (15 failed families), `ctrl_bypass` (7 failed families, `response_ratio=0.0`), `ctrl_naive_linear` (13), `ctrl_strong_pairwise` (13), `ctrl_strong_vel_nav` (12), `ctrl_strong_bch1` (3: `R06`, `R09`, `pooled_sla`), `ctrl_strong_isotropic` (13), `ctrl_strong_no_smooth` (5), `ctrl_strong_nofeather` (3), `ctrl_strong_ols_nofeather` (13), `ctrl_strong_deg1_drift` (13).

---

## 5. Verified Native Harbor 0.28.0 Receipts — PASS

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-222-miccai-synthrct-scalable-condition-oracle/bme-222-miccai-synthrct-scalable__zNpDRbP`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `reward_valid = true`, `exception_info = null`, `task_checksum = be43d913e032da7d117938051649903977b0286845e3cca106db51e925cf445c`
  - `verifier/results.json`: `50 / 50` checks passed across all 15 families, `elapsed_sec = 16.51 s`, `peak_rss_mb = 759.2 MiB`, `stdout_bytes_leaked = 0`, `os_stdout_bytes = 0`, `determinism_no_state_leak max_abs_diff = 0.0`.
  - Pooled oracle headroom (all `>= 15%`):
    - Landmark: `0.041039 <= 0.0695` (**+40.95%**)
    - CT: `4.587408 <= 5.8` (**+20.91%**)
    - Log volume: `0.005628 <= 0.00855` (**+34.17%**)
    - Transition: `0.014150 <= 0.019` (**+25.53%**)
  - *Note*: Worst-regime oracle CT is `6.6663 <= 7.12` (+6.37% on `R12_combined_adversarial`), while the other 3 worst-regime metrics have `20.90%–28.57%` margin and Role B's independent blind `ref_full` reaches `4.02 HU` pooled (+30.6%). Non-blocking.
- **Nop** (`bme-222-miccai-synthrct-scalable-condition-nop/bme-222-miccai-synthrct-scalable__SMtxY7A`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `reward_valid = true`, `exception_info = null`, identical `task_checksum = be43d913e032da7d117938051649903977b0286845e3cca106db51e925cf445c`
  - `verifier/results.json`: `7 / 50` checks passed (only static integrity/startup/stdout/memory checks); all functional & SLA checks fail cleanly with `NotImplementedError`.
- **Freshness**: All task file modification timestamps (`<= 2026-12-30 19:36:54.88`) strictly precede the Harbor oracle (`19:36:55.76`) and nop (`19:37:36.47`) executions.

---

## 6. Final Decision

All mandatory Iron Law, authenticity, anonymity, fairness, discrimination, and Harbor receipt gates pass with **0 defects** and **score 96 / 100**. Approved as **`ready_for_luna`**.
