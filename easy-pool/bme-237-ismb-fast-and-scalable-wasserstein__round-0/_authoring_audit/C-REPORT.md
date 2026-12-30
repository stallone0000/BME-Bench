# Role C Independent Audit Report — `bme-237-ismb-fast-and-scalable-wasserstein`

- **Verdict**: **`ready_for_luna`** (APPROVED)
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only execution, `gpus = 0`)

---

## 1. Strict 2025–2026 Paper + Official Repo Verification

| Check | Result | Evidence |
|---|---|---|
| Publication Year | **PASS** | `seed_spec.json` records `pub_year = 2025` (ISMB 2025, `arXiv:2411.00614v2`, 21 Apr 2025). |
| Full-Text Paper (`paper.txt`) | **PASS** | Exists at `authoring/.../paper.txt` (symlink to prefetched); **58,251 bytes** (`>= 14,000` threshold); verified authentic full text of Chen et al. (2025). |
| Valid PDF (`paper.pdf`) | **PASS** | Exists at `authoring/.../paper.pdf` (symlink to prefetched); `file -L` confirms valid `PDF document, version 1.5`. |
| `PROVENANCE.md` Mapping | **PASS** | Maps Paper Fig 1, Eqs (1–6), (9–16), and Figs 2–4 to concrete upstream files/lines (`w1ot/layers.py:9–39,74–93,118–129`, `w1ot/models.py:8–50`, `w1ot/ot.py:136–226,227–357,375–409`, `w1ot/eval.py:10–76`, `Experiments/*.py`). |
| Official Repo & Exact `head_sha` | **PASS** | `authoring/.../upstream-repo/` exists; `git rev-parse HEAD` == `4598d6c51636d1e1a9d04dab0aff2006ceac44ac`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Critical-Path Source Integration | **PASS** | `environment/panel/layers.py` (`process_group_size`, `GroupSort`, `CayleyLayer`, `cayley`), `panel/models.py` (`LBNN`), and `panel/geometry.py` (`Geometry.field` / `Geometry.transport` adapted from `w1ot/ot.py::_transport_GAN`) are directly integrated on the mandatory execution path. `grade.py` checks byte-for-byte SHA-256 of all 5 immutable files and enforces `issubclass(Transport, Geometry)` + exact `score`/`direction`/`transport` equivalence (`atol=1e-12`). `standalone_bypass` failed with reward `0.0`. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

Recursive case-insensitive scan across `tasks/bme-237-ismb-fast-and-scalable-wasserstein/` for paper title, author names (`Yanshuo`, `Zhengmian`, `Heng Huang`), venue (`ISMB`), `wasserstein`, `w1ot`, `poseidonchan`, `2411.00614`, `arXiv`, `bioRxiv`, `doi.org`, `github.com`, `gitlab.com`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`):

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: **0 matches** (100% clean). `environment/LICENSE` is standard GPL-3.0 text with no identifying repo/author footer.
- **Hidden `tests/`**: Only line 1 docstring of `tests/grade.py` mentions the task ID (`bme-237-ismb-fast-and-scalable-wasserstein`); zero local/provenance leaks.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, no `[verifier.environment]` block, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.

---

## 3. Real-BME-Systems Authenticity Audit

- **Domain & Systems Computation**: Authentic single-cell perturbation optimal-transport inverse problem grounded in 1-Lipschitz Cayley-parameterized neural Kantorovich potentials (`LBNN` with 24-pair `GroupSort` and exact `cayley` orthonormal layers) and autograd transport rays (`-grad phi(x)`). Recovers cell-specific 9-dose saturating Hill distance fields (`(160, 9, 40)`) and 48-marker log-intensity reconstructions (`y = x + s * direction`) from pooled 3-well × 5-dose noisy dual-detector histograms across 160 gates per plate, including interpolation at 4 unobserved intermediate doses under hard feasibility and phenotype-order constraints.
- **Container & Runtime Hygiene (`environment/Dockerfile`)**:
  - Uses authorized base image `FROM bmebench-base-compbio-gpu:arm64`.
  - Preserves default `root` user required by Harbor.
  - Sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
  - 100% offline deterministic (`COPY . /workspace/`, no network installs).
  - Peak working memory verified at **798.49 MiB** (oracle) and **801.58 MiB** (nop), well within the `<= 3072 MiB` budget.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **No Algorithm Recipe Leakage**: `environment/CONTRACT.md` specifies the data layout, geometry law, saturating Hill generative family, smooth low-frequency rank variation (`<= 3` cycles, flat endpoint derivatives), exposure mixture, dual Gaussian bin-probability law `P(field)`, hard constraints, 5 gate-level metrics, and 12-regime × 3-plate aggregation/ceilings without revealing solver recipes (no mention of Gauss-Newton/Fisher scoring, LM damping, two-stage continuation, prior variances, or alternating isotonic projection).
- **Non-Triviality & Baseline Discrimination**: Verified directly from `authoring/.../b-controls/` outputs:
  - `nop`: reward **0.0** (13/76 passed; fails all 12 regimes + 5/5 pooled SLAs).
  - `standalone_bypass`: reward **0.0** (1/2 passed; blocked by `ot_transport_interface`).
  - `static_k0_hill`: reward **0.0** (17/76 passed; fails 11/12 regimes + 5/5 pooled SLAs).
  - `decoupled_det0_only`: reward **0.0** (34/76 passed; fails 10/12 regimes + 5/5 pooled SLAs).
  - `strong_competent_baseline` (bug-free multi-start 7-mode cosine Hill solver using both detectors, exact Gaussian bin likelihood, analytic Fisher scoring, and fixed `15*k^2` penalty): reward **0.0** (64/76 passed; fails quantitatively on **4 hidden regimes** — `R02` 4/5, `R03` Local, `R05` Local, `R06` Local — and **4/5 pooled SLAs** `Cell`/`Mean`/`Local`/`Detector`, plus `phenotype_rank_order`).
- **Oracle Cleanliness (`solution/solve.sh` & `solution/fit.py`)**: `solve.sh` copies `fit.py` to `/workspace/panel/ot.py`. `fit.py` uses only `numpy`, `scipy`, and `panel.geometry.Geometry` on the in-memory `data` dictionary; zero `/tests/` access, zero disk/network I/O, zero cross-plate state.

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

Inspected `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-237-ismb-fast-and-scalable-wasserstein-{oracle,nop}` directly:

| Run | `reward.txt` | `exception_info` | `reward_valid` | Checks Passed | Subprocess / Total Time | Peak RSS | `task_checksum` |
|---|---:|---|---|---:|---:|---:|---|
| `oracle` | **1.0** | `null` | `true` | **76 / 76** | `31.203 s` / `40.183 s` | `798.49 MiB` | `7a8d32b5c4095a9dbb969ce4890ee4770417865b9c9337ae482f5fc8e703bfae` |
| `nop` | **0.0** | `null` | `true` | **13 / 76** | `2.108 s` / `11.169 s` | `801.58 MiB` | `7a8d32b5c4095a9dbb969ce4890ee4770417865b9c9337ae482f5fc8e703bfae` |

- File mtimes in `tasks/bme-237-ismb-fast-and-scalable-wasserstein/` all predate both Harbor runs (`21:51:42` vs `22:03:52` / `22:04:26`), confirming receipts correspond to the exact current task tree.
- Immutable SHA-256 digests in `tests/grade.py` match all 5 shipped files in `environment/` byte-for-byte.
- Oracle headroom across all 5 pooled metrics (`+18.12%` to `+46.25%`) and all 60 regime-metric checks (`+15.66%` to `+72.41%`, worst `R08_low_yield_sparse_Detector = +15.66%`) satisfies `>= 15%` throughout. Verifier timeout `600 s` is `14.9x` oracle wall time (`40.18 s`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **Exact Ray Linearity & Phenotype Rank Preservation (`gen_plates.py` L232–236, `grade.py` L432–438)**:
   - `gen_plates.py` verifies `min(abs(pre_final[..., 0::2] - pre_final[..., 1::2])) > 1e-5` (no activation ties at controls) and `max(|(score(x+6d) - score(x)) - 6|) < 1e-9` on every generated plate.
   - `grade.py` evaluates exact `-geom.phi(y_pred)` without assuming linearity, orders cells via `np.argsort(geom.score, axis=1, kind="stable")` (matching CONTRACT tie-breaking by smaller input index), and checks `min(diff) >= -1e-8` with no clamping. Exact match.
2. **Error Metrics & Forward Probability Law (`grade.py` L440–453, `gen_plates.py` L169–185)**:
   - `Cell` (`RMS(e)`), `Mean` (`RMS_d ||mean_i(e * direction)||_2`, no marker-count division), `Local` (`RMS(diff_rank(e))`), `Dose` (`RMS(diff_dose(e))`), and `Detector` (`sqrt(0.5 * mean_{w,p} sum_b (sqrt(P_pred) - sqrt(P_true))^2)`, equal histogram weight) match `CONTRACT.md` verbatim.
   - `forward_probs_from_mu` uses `ndtr((edge - mu)/sigma)` with `(-inf, edge[0])`, `[edge[b-1], edge[b])`, `[edge[22], +inf)`, uniform `1/N` representative averaging, and `mix @ p_dose` over even doses `0::2`. Exact match.
3. **Regime & Pooled Aggregation (`grade.py` L36–51, L480–524)**:
   - 12 regimes × 3 plates × 160 gates = 480 gates/regime (arithmetic mean); pooled = RMS across 12 regimes; unrounded float64 `<=` comparison against exact `CONTRACT.md` ceilings. Exact match.

---

## Final Decision

All authenticity, paper/repo grounding, anonymity, fairness, headroom, baseline-discrimination, and Harbor 0.28.0 verification gates pass with **0 defects**. Approved as **`ready_for_luna`** (score **96**).
