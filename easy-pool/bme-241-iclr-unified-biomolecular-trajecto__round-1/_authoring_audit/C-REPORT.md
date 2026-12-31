# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-241-iclr-unified-biomolecular-trajecto`, Round 1)

## Verdict Summary
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**
- **Harbor 0.28.0 Receipts**: `oracle = 1.0` (`exception_info: null`, 391/391 checks, 49.985 s, 970.89 MiB RSS), `nop = 0.0` (`exception_info: null`, 6/391 checks)
- **Real-Systems Authenticity**: Verified (`true`)
- **Anonymity & Provenance Hygiene**: Clean (`true`, 0 leaks)

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification
| Check | Evidence | Status |
|---|---|---|
| Publication Year (`2025–2026`) | `seed_spec.json`: `pub_year = 2026`, `venue = "ICLR"`, arXiv `2602.07588v2` (27 Feb 2026) | PASS |
| `paper.pdf` on disk & valid PDF | Dereferenced symlink: 8.5 MiB, `PDF document, version 1.7, 14 page(s)` | PASS |
| `paper.txt` on disk (`>= 14,000` chars) | 89,429 characters (90,361 bytes, 2,797 lines); verified full text of *"Unified Biomolecular Trajectory Generation via Pretrained Variational Bridge"* | PASS |
| `PROVENANCE.md` mapping | Maps Paper `§3.1–3.3`, `§4.1–4.2`, `Eqs 1–12`, `Appendices B.1, C.1–3, E.1–4, F.3–7, G.3` to `module/model.py`, `module/graph.py`, `module/torchmd_et.py`, `module/interpolant_matcher.py`, `eval_prot.py`, `utils/geometry.py`, `eval_complex.py`, `eval_dock.py`, plus Round 1 benchmark extensions | PASS |
| `upstream-repo/` & exact `head_sha` | `git rev-parse HEAD == c08e5e3cd49d45c6d748387e78224843bd356f50`, matching `seed_spec.json` and `PROVENANCE.md` | PASS |
| Substantive upstream integration on critical path | `environment/interpolant_matcher.py` 4,037-byte prefix (15 `StochasticInterpolantMatcher` methods) verbatim from `upstream-repo/module/interpolant_matcher.py`; `environment/geometry.py` (`kabsch_numpy`) verbatim from `upstream-repo/utils/geometry.py`. Enforced via SHA-256 + AST + pre/post runtime binding + independent `expectation_on_den`/`drift` checks. `standalone_bypass` verified `0.0` (6/391 checks) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- Executed full case-insensitive scan across the entire `tasks/bme-241-iclr-unified-biomolecular-trajecto/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title, author names (`Ziyang Yu`, `Wenbing Huang`, `Yang Liu`), venue (`ICLR`), arXiv/bioRxiv/DOI/GitHub/GitLab URLs, repo/model acronyms (`yaledeus`, `pvb`, `dyVAE`, `dyAdjMatch`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`): **0 matches (CLEAN)**.
- Confirmed no extraneous `README.md`, `__pycache__`, or hidden artifacts in `tasks/bme-241-iclr-unified-biomolecular-trajecto/`.
- Confirmed `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and contains **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene
- **Container & Runtime**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`, and operates 100% offline. `gpus = 0` matches `CONTRACT.md` ("Work offline on two CPU cores... No GPU or external data is needed").
- **Authentic Computational Structural Biology**: Models a 4-helix rigid Cα assembly (`N = 52`, 4 chains × 13 residues, `F = 144` transitions, `B = 256` equilibrium bank samples) undergoing coupled 3-DOF damped inertial collective dynamics, transient reversible right-handed single-helix screw excursions absent from the static bank, overlapping spinless persistent axial registration faults, per-record random SO(3)×R³ observation poses, blockwise anisotropic detector gain changes (`[0.82, 1.18]`), stochastic interpolant bridge acquisition noise, sparse point outliers up to `13 Å`, and extended whole-chain occlusions. Not a stdin/stdout JSONL puzzle and not a black-box ML `model.fit()` wrapper.
- **Resource & Determinism Budgets**: Peak RSS `970.89 MiB <= 3072 MiB` (3.16× below limit); wall time `49.985 s <= 600 s` (12.0× below limit); repeat call after 383 intervening calls reproduces both `(v, den)` with `max_abs_diff_v = 0.0`, `max_abs_diff_den = 0.0` (`<= 1e-9`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit
- **Non-Trivial / Non-Self-Certifiable**: Joint non-convex inverse problem coupling manifold chart fitting, robust SO(3)×R³ pose consensus, discrete 9-state Markovian screw-vs-slip inference, changepoint detector gain calibration, and rigid/steric geometric projection. `CONTRACT.md` specifies the physical forward model, units, invariants, and exact scoring definitions without leaking solution recipes.
- **Solution Hygiene**: Inspected `solution/solve.sh` and `solution/method.py`; strictly uses function arguments and NumPy/SciPy, zero `/tests/` references, zero environment/network access, zero hardcoding.
- **Discrimination Controls (verified directly from `b-controls/out_final/*/results.json`)**:
  - `harbor_nop`: **`0.0`** (6/391 checks)
  - `standalone_bypass`: **`0.0`** (6/391 checks)
  - `decoupled_uncalibrated`: **`0.0`** (14/391 checks, 6/6 regimes failed)
  - `b_strong_baseline`: **`0.0`** (360/391 checks, 6/6 regimes failed)
  - `a_strong_baseline`: **`0.0`** (391/391 geometry-valid, 6/6 regimes & 4/5 pooled axes failed)
  - `a_uncalibrated`: **`0.0`** (391/391 geometry-valid, 6/6 regimes & 4/5 pooled axes failed)
  - `a_matched_filter`: **`0.0`** (391/391 geometry-valid, 5/6 regimes & 2/5 pooled axes failed)
  - **`r0_winner` (Round 0 winning solver)**: **`0.0`** (391/391 geometry-valid, **6/6 regimes & 5/5 pooled axes failed** — `obs_frame = 1.0065` vs `0.446`, `fast = 0.6523` vs `0.355`, `quiet = 0.4373` vs `0.190`, `contact = 0.012403` vs `0.00591`, `chain_gaps = 0.4687` vs `0.324`)
- **Fair Oracle Headroom**:
  - All 5 pooled oracle metrics on Role B's independent hidden suite carry **`18.53%–32.49%`** headroom (`>= 15%`): `obs_frame` 28.83%, `fast_motion` 32.49%, `quiet_motion` 20.05%, `contact_disagreement` 18.53%, `chain_gaps` 30.14%.
  - 29/30 individual regime×metric cells carry `19.5%–41.8%` headroom; the tightest single cell is `R5_nonstationary_kinetics` contact disagreement (`0.005354` vs `0.00613`, `12.66%` headroom), while Role A's dev and fresh suites both have `16.39%–27.10%` across all 60 cells.

---

## 5. Native Harbor 0.28.0 Receipts Verification
Verified timestamps confirm both Harbor runs executed **after** the final modification of all task and test files (`verify_hidden.py` mtime `2026-12-30 23:53:12 +0800`):
- **Oracle Job** (`synth/b-verify-jobs/bme-241-iclr-unified-biomolecular-trajecto-oracle`, `23:53:19–23:54:23`):
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info: null`
  - `verifier/results.json`: `counts = {total: 391, pass: 391, fail: 0}`, all 6 regimes (`64/64` each) + `integrity (6/6)` + `determinism (1/1)` + `memory` passed, `elapsed_sec = 49.985`, `peak_mib = 970.89`.
- **Nop Job** (`synth/b-verify-jobs/bme-241-iclr-unified-biomolecular-trajecto-nop`, `23:54:27–23:54:42`):
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info: null`
  - `verifier/results.json`: `counts = {total: 391, pass: 6, fail: 385}`, `reward = 0.0`.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/verify_hidden.py` vs `environment/CONTRACT.md`)
1. **SHA-256 & AST Anti-Bypass Constants (`verify_hidden.py` L21–24, L840–917)**: Independently recomputed `decoder.py` (`550742a9...`), `geometry.py` (`695534be...`), and the exact 4,037-byte `interpolant_matcher.py` prefix before `    def recover` (`bc6cecac...`); all three match byte-for-byte.
2. **Proper Rigid Chain SVD Invariant (`verify_hidden.py` L981–997)**: Computes `C = ref_c.T @ pred_c` per chain and frame in float64, `R = U diag(1, 1, sign(det(U @ Vt))) Vt`, and asserts `max ||ref_c @ R - pred_c||_2 <= 1e-5 Å`. Exact 1:1 match with `CONTRACT.md`.
3. **Fast/Quiet Lag-2 Motion Partition & Float32 Alignment (`verify_hidden.py` L1013–1031)**: Aligns `G[k]` and `P[k]` via `geometry.kabsch_numpy(frame, ref)[0]` (retaining float32 rounding), promotes to float64, computes `L(X,k,c)` over `k=0..141, c=0..3` in `(k, c)` row-major order, sorts stably (`kind="mergesort"`) so ties break by increasing `k` then `c`, and scores first `284` (quiet) and last `114` (fast). Exact 1:1 match with `CONTRACT.md`.
4. **Unaligned Contact Disagreement, Transverse Chain-Gap Error & Screw Handedness (`verify_hidden.py` L310–337, L709–713, L1033–1047)**: Strict `< 10.0 Å` (`d2 < 100.0`) on unaligned inter-chain `i < j` pairs across all records; transverse gap error projects aligned `E[k, sl]` orthogonally to normalized `sum((j-6) * T[k, 13c+j])` on fully missing chains; `rodrigues_row` applies `I - sin(theta) K + (1 - cos(theta)) K^2` matching right-handed row-vector rotation `x @ R` consistent with `solution/method.py`.

---

## Minor Non-Blocking Observations (No Repair Needed)
- One single regime cell (`R5_nonstationary_kinetics` contact disagreement) sits at `12.66%` oracle headroom on Role B's suite, while all 5 pooled headrooms are `18.53%–32.49%` and all 29 other cells are `19.5%–41.8%`.
- `verify_hidden.py` computes the bridge draw `A_t = (1-t)A + tG + sigma*sqrt(t(1-t))*z` directly in NumPy (mathematically identical to `StochasticInterpolantMatcher.sample_xt`) while strictly enforcing upstream `expectation_on_den`, `drift`, and `kabsch_numpy` on the critical evaluation path.
