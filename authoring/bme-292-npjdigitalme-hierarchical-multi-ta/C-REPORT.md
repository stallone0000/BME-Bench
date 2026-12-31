# Role C Independent Audit Report — `bme-292-npjdigitalme-hierarchical-multi-ta`

**Verdict**: **APPROVED (`ready_for_luna`)**  
**Audit Score**: **95 / 100**  
**Real Defects**: **0**

---

## 1. Strict 2025–2026 Paper & Official Upstream Repo Grounding (PASS)

| Item | Verification Result | Evidence |
|---|---|---|
| Publication Year | **PASS** (`2026`) | `seed_spec.json`: `pub_year = 2026`, `npj Digital Medicine`, DOI `10.1038/s41746-026-02988-6`. |
| `paper.pdf` | **PASS** (valid PDF) | Exists on disk (symlinked to prefetched copy): `PDF document, version 1.7, 30 page(s)`, `5,102,479` bytes. |
| `paper.txt` | **PASS** (`>= 14,000` chars) | Exists on disk: `70,253` chars full text of the 2026 paper. |
| `upstream-repo/` | **PASS** (exact HEAD SHA) | `git rev-parse HEAD` == `74549fcceda37e98bbce939848ec6cba6b67d1cd` (exact match to `seed_spec.json` and `PROVENANCE.md`). |
| `PROVENANCE.md` Mapping | **PASS** | Concrete section/figure/equation table mapping §§4.1, 4.3, Fig 6; §4.4, Fig 5; §4.5 Eqs 1–2; §4.6 Eqs 3–7; §§2.1–2.5, 3, 4.2, 4.7, 4.8 to upstream files (`dataset.py`, `normalization.py`, `augmentation.py`, `mtl_models.py`, `deep_models.py`, `losses.py`, `checkpoints/hmtl_mmoe_dwa_example.pt`). |
| Substantive Upstream Integration | **PASS** | `environment/normalization.py` and `environment/losses.py` are directly derived from upstream `src/data/normalization.py` and `src/models/losses.py` (preserving all existing methods and hierarchy mappings). `environment/model.py` implements upstream `MMoEMTL`, `Expert`, `GatingNetwork`, `TaskHead`, and `DEFAULT_TASKS`. Independent container check confirmed `environment/weights.f32` matches upstream `checkpoints/hmtl_mmoe_dwa_example.pt` (SHA-256 `1eca97d7...`) across all **613,732** floating-point parameters with `max_diff = 0.000e+00`. Anti-bypass proved via `ctrl2_standalone_bypass` (`reward = 0.0`). |

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)

- **Case-insensitive grep across all text files in `tasks/bme-292-npjdigitalme-hierarchical-multi-ta/`**: **0 matches** for paper title, author names (`Peng Wu`, `Huashuo Dong`, `Ziyun Ding`, `Tianyuan Gao`, `Weixin Kong`, `Yitian Liu`, `Rui Song`, `Huanghe Zhang`), venue (`npj`, `Digital Medicine`), DOI (`10.1038`, `10.21203`), ResearchSquare/arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`environment/NOTICE` & `LICENSE`**: Standard Apache 2.0 retention matching upstream verbatim; contains only generic project shorthand (`H-MTL`) with zero author names, paper title, venue, DOI, or URLs.
- **`task.toml`**: Verified `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T08_BSWS"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Task-root `README.md`**: Absent (no leak).

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Authentic Biomedical Engineering Computation**: Executes 4-site wearable IMU gait signal recovery (head, lower back, left foot, right foot; 36 channels at 100 Hz; exact rigid-body SO(3) gravity kinematics `A = L + G`, `||G|| = 9.81 m/s²`, `dG/dt = -W × G`) coupled directly into the frozen upstream 10-task MMoE 1D-CNN gait assessment model (`weights.f32`) and clinical hierarchy probability reconciliation (`binary`/`coarse`/`fine` pathology taxonomy). Neither a JSONL stdin/stdout puzzle nor a generic black-box `model.fit()` wrapper.
- **Dockerfile & Runtime Environment**:
  - Uses authorized `bmebench-base-neuro-signal:arm64`.
  - Retains default `root` user.
  - Pins 2-thread CPU caps (`OPENBLAS/MKL/OMP/TORCH_NUM_THREADS=2`) and copies pristine `normalization.py`/`losses.py` to `/opt/frozen` (`chmod 700`).
  - Peak total RSS during Harbor oracle verification: **1152.29 MiB** (`<= 3072 MiB` / `3 GiB` limit).
  - Wall-clock verify time: **102.67 s** (`<= 550 s` internal limit, `5.84×` under 600 s verifier timeout).
  - 100% offline and bit-exact deterministic (`max_restore_diff = 0.00e+00`, `max_reconcile_diff = 0.00e+00` across reversed replay and fresh worker process).

---

## 4. Anti-Shortcut, Fairness & Oracle Integrity Audit (PASS)

- **Non-Triviality & No Recipe Leaks**: `CONTRACT.md` specifies signal/coordinate conventions, physical invariants, interfaces, metrics, and passing thresholds without leaking closed-form algorithmic recipes. The coupled phase-tracking, time-varying SO(3) mounting/slip/drift/bias/artifact/packet-loss recovery and hierarchical reconciliation problem is neither self-fuzzable nor a trivial convex KKT check.
- **Oracle Integrity (`solution/solve.sh`, `restore.inc`, `reconcile.inc`)**: Audited all three files. `solve.sh` cleanly injects `restore.inc` and `reconcile.inc` into `/workspace/{normalization.py,losses.py}`. The solution implements authentic physics/signal processing (circular min-sum DP stride clock, banded Gauss-Newton SO(3) periodic cubic-spline smoother, and nested weighted-median hierarchical reconciliation). Zero reading of `/tests/`, zero seed hardcoding, zero shortcuts.
- **Discrimination Controls (`b-controls/results/`)**: Independently verified all 4 Role B wrong-control result artifacts:
  - `ctrl1_nop`: **reward 0.0** (`8/24` passed; `NotImplementedError`).
  - `ctrl2_standalone_bypass`: **reward 0.0** (`10/28` passed; fails `integrity_and_interface` + all 4 quantitative families).
  - `ctrl3_decoupled_static`: **reward 0.0** (`11/28` passed; fails all 4 quantitative families, pooled `L=0.4032, W=0.2038, G=0.3522, D=0.1852, H=0.1325`).
  - `ctrl4_strong_competent` (genuinely competent classical baseline: PCHIP gap fill + cadence/phase grid search + sliding-window Kabsch SO(3) + Savitzky-Golay denoising + gravity norm projection + blended reconciliation): **reward 0.0** (`11/28` passed; passes all integrity/invariant/determinism checks, fails all 5 pooled metrics `L=0.3357, W=0.1558, G=0.4324, D=0.0831, H=0.0823` and all 12 conditions across all 4 quantitative families).
- **Oracle Headroom**: All 5 pooled continuous metrics have `>= 15%` headroom:
  - `L`: `0.087755 <= 0.191` (**+54.06%**)
  - `W`: `0.025805 <= 0.062` (**+58.38%**)
  - `G`: `0.030152 <= 0.056` (**+46.16%**)
  - `D`: `0.029789 <= 0.076` (**+60.80%**)
  - `H`: `0.028029 <= 0.0338` (**+17.07%**)
  - Every individual condition passes cleanly; tightest per-condition margin is `C04_differential_bias` `H = 0.03380 <= 0.03865` (`+12.54%` condition headroom).

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts (PASS)

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-292-npjdigitalme-hierarchical-multi-ta-oracle/bme-292-npjdigitalme-hierarchica__V2vJotJ`)**:
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info: null`, `n_errored_trials: 0`, `verifier_result.rewards.reward == 1.0`
  - `verifier/results.json`: **28 / 28** checks passed across all 7 families (288/288 subjects valid), `elapsed_sec = 102.671 s`, `total_mem_mib = 1152.29 MiB`.
- **Nop (`bme-292-npjdigitalme-hierarchical-multi-ta-nop/bme-292-npjdigitalme-hierarchica__Z8UjQ6R`)**:
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info: null`, `n_errored_trials: 0`, `verifier_result.rewards.reward == 0.0`
  - `verifier/results.json`: **8 / 24** checks passed (16 failed: all 288 subjects raise `NotImplementedError`, all functional/quantitative families fail), `elapsed_sec = 11.387 s`, `total_mem_mib = 1132.91 MiB`. *(Minor note: `B-REPORT.md` quoted `9.35 s` from the standalone `ctrl1_nop` run rather than the Harbor `nop` receipt's `11.39 s`; both give `reward = 0.0` with zero exceptions.)*

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) (PASS)

1. **Rigid-Body IMU Physics in `tests/gait_synth.py`**: Executed across all 288 generated cases (`12 × 24`) inside `bmebench-base-neuro-signal:arm64`:
   - `max | ||G|| - 9.81 | = 5.329e-15` (exact machine precision).
   - Upright gravity convention verified (`mean G_z` across sites: `[9.692, 9.666, 9.150, 9.322] m/s²`).
   - Analytical SO(3) right-Jacobian kinematics verified directly (`|W_num - J_r @ drv/dt| = 3.618e-11`), confirming exact `dG/dt = -W × G` consistency.
   - Clean signal max magnitude `42.30 <= 200.0`.
2. **Metric `D` and `H` Alignment (`tests/verify.py` vs `CONTRACT.md`)**:
   - `D` slices `21:24` (left foot `L`) and `30:33` (right foot `L`) with `np.diff(..., axis=0)` (no division by `dt`), matching `CONTRACT.md` verbatim.
   - `H` averages across all 10 `DEFAULT_TASKS`: `0.5 * L1` probability distance on the 6 classification heads (reconciled probabilities for `binary`/`coarse`/`fine`, raw softmax for auxiliary classification heads; targets = raw softmax of clean logits) and raw scalar MAE on the 4 regression heads, matching `CONTRACT.md` verbatim.
3. **Hierarchical Consistency Invariants (`tests/verify.py` vs `CONTRACT.md`)**:
   - Validates shapes `(5,2), (5,3), (5,8)`, `[0,1]` bounds, row-sum error `<= 1e-7`, exact tree marginal sums (`0->0`, `1:5->1`, `5:8->2`; `0->0`, `1:3->1`) within `1e-7`, and pristine `/opt/frozen/losses.py` `HierarchyConsistencyLoss(1.0).double()` on `log(p + 1e-12) <= 1e-7` (independently verified on an exact consistent triple: `-5.000e-10 <= 1e-7`).
