# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-245-pnas-stim1-transmembrane-helix-dim`

- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`95 / 100`**
- **Real Defects**: **`0`**
- **Subdomain / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only offline execution, `gpus = 0`, authorized `bmebench-base-compbio-gpu:arm64` base image)

---

## 1. Strict 2025–2026 Paper + Official Upstream Repository Verification

- **Seed Metadata (`seed_spec.json`)**: `pub_year = 2025`, PNAS (`doi:10.1073/pnas.2506516122`), bioRxiv preprint `2025.03.09.638703` (posted March 13, 2025), official upstream repo `https://github.com/bio-phys/aimmd`, `head_sha = c117fa88ae1ae2221c75987ff1dc81e100c1a99e`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-245-pnas-stim1-transmembrane-helix-dim/paper.txt` exists (symlink to prefetched full text): **82,286 bytes** (`>= 14,000` chars), verified full text of Horvath et al. (2025), *"STIM1 transmembrane helix dimerization captured by AI-guided transition path sampling"*.
  - `authoring/bme-245-pnas-stim1-transmembrane-helix-dim/paper.pdf` exists (symlink to prefetched PDF): **9,703,557 bytes**, valid **PDF 1.5**, **27 pages** (`pdfinfo` verified).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/figure/equation mapping from §§2.1–2.6, 4.1–4.9, Figs. 2 & 5, Eqs. (1)–(3) to `aimmd/base/rcmodel.py`, `aimmd/base/trainset.py`, `aimmd/ops/selector.py`, `aimmd/distributed/pathmovers.py`, `aimmd/analysis/hipr.py`, and `aimmd/symreg/`.
- **Upstream Repo Integration on Critical Path**:
  - `upstream-repo/` HEAD verified exact: `c117fa88ae1ae2221c75987ff1dc81e100c1a99e`.
  - Verbatim non-trivial frozen-line overlap between `upstream-repo/` and `tasks/.../environment/core/`:
    - `core/rcmodel.py`: **90 / 96** lines verbatim from `aimmd/base/rcmodel.py` (`RCModel` ABC, `n_out`, `log_prob`, `q`, `__call__`, `_p_binom`, `z_sel`).
    - `core/selector.py`: **42 / 47** lines verbatim from `aimmd/ops/selector.py` (`RCModelSelector`, `distribution`, `_lorentzian`, `_gaussian`, `_biases`).
    - `core/trainset.py`: **172 / 176** lines verbatim from `aimmd/base/trainset.py` (`TrainSet`, `TrainSetIterator`, `transitions`, `iter_batch`, `append_point`).
  - Frozen `driver.py` executes `Surface(RCModel)` via `RCModel.__call__` and `Planner(RCModelSelector)` via `RCModelSelector._biases` (`z_sel -> q -> log_prob -> _log_prob`). Role B's `tests/grade.py` verifies byte-exact frozen files/prefixes, subclass inheritance, unmodified/unshadowed base methods, and runtime hook call traces (`02_standalone_bypass` caught and failed with `reward = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Executed exhaustive case-insensitive grep across all files in `tasks/bme-245-pnas-stim1-transmembrane-helix-dim/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for:
  - Paper title, protein (`STIM1`), authors (`Horvath`, `Jung`, `Grabmayr`, `Fahrner`, `Romanin`, `Hummer`), venue (`PNAS`), DOI (`2506516122`), preprint (`638703`, `bioRxiv`, `arXiv`), upstream repo/org (`aimmd`, `bio-phys`, `github`, `gitlab`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and task IDs (`bme-245`, `bme25`).
- **Result**: **0 leaks**. The only URLs present are standard FSF GPLv3 license notices (`https://www.gnu.org/licenses/`, `http://fsf.org/`) in `environment/core/` headers and `environment/core/LICENSE`.
- **`task.toml` check**: `author_name = "BME-Bench"`, no `[verifier.environment]`, clean resource settings (`cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`). No task-root `README.md` exists.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Gate

- **Biomedical Engineering Authenticity**: Genuine computational structural biology / transition path sampling inverse problem built directly on the vendored `aimmd` binary `RCModel`, `RCModelSelector`, and `TrainSet` stack. Requires coupled statistical-mechanics inference of a reversible continuous-time Markov jump process (smooth + localized free-energy surface $F(r,\phi)$ and spatially varying anisotropic mobilities $D_r, D_\phi$) from nonuniformly exposed local Poisson jump counts, biased paired first-passage shooting outcomes, and 77-channel SE(2)-invariant 37-residue two-helix backbone/side-chain contact and tilt descriptors, followed by Pareto-balanced shooting-point proposal reweighting (`Planner.correction`). Not a toy JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, caps BLAS/OMP/MKL/Torch threads to 2, and runs 100% offline on CPU (`gpus = 0`, so no `docker-compose.yaml` is needed).
  - Peak child RSS during full 384-window oracle evaluation: **`183.2 MiB`** (`187,636 KiB`, well within the `3,072 MiB` budget).
- **Oracle & Verifier Hygiene**:
  - `solution/solve.sh` strictly appends only after `# === EXTENSION ===` in `core/rcmodel.py` and `core/selector.py`; zero `/tests/` access, zero cheating.
  - `tests/test.sh` uses `mktemp -d` with `trap cleanup EXIT`, sets fallback `reward.txt` / `results.json` on crash, and exits `0`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Non-Triviality & Zero Recipe Leakage**: Problem is neither self-fuzzable nor self-certifiable convex KKT; `CONTRACT.md` specifies exact grid coordinates, periodic wrapping, physical assumptions, observation schemas, frozen boundaries, metric formulas, and inclusive ceilings without leaking closed-form basis functions, regularization weights, adjoint linearization steps, or selector tempering exponents.
- **Fairness & Oracle Headroom**: Every graded invariant, metric formula, and pooled/per-regime ceiling in `tests/grade.py` is explicitly specified in `instruction.md` + `environment/CONTRACT.md`. All 5 continuous pooled metrics provide **`16.44%–34.19%`** oracle headroom (worst per-regime headroom **`12.31%–30.75%`**). Zero flaky host-load timing benchmarks (`10.455 s` oracle verify time vs `600 s` timeout = `57.4×` margin).
- **Wrong-Control & Strong-Baseline Discrimination (Verified in `b-controls/out/` after final `workload.py` update)**:
  - `01_nop`: `reward = 0.0` (`20/71`, fails 13/14 families).
  - `02_standalone_bypass`: `reward = 0.0` (`17/71`, fails `integrity_and_anti_bypass` + all 13 metric families).
  - `03_decoupled_isotropic`: `reward = 0.0` (`49/71`, fails 11/14 families).
  - `04_strong_competent_baseline` (bug-free 2-stage anisotropic regularized reversible CTMC via L-BFGS-B + smooth shooting logit-residual refinement + mass-weighted Lorentzian selector): **`reward = 0.0`** (`53/71`, fails **12/14 families** across 3 pooled axes: `commitment 0.01987 > 0.0180`, `equilibrium 0.07513 > 0.0740`, `shooting_concentration 0.34352 > 0.332`).
  - `05_strong_counts_only_pareto` (anisotropic regularized reversible CTMC on local counts + exact Pareto-optimal selector): **`reward = 0.0`** (`63/71`, fails **5/14 families**: `pooled_sla`, R05, R08, R09, R12 on `commitment 0.02424 > 0.0180` and `equilibrium 0.07513 > 0.0740`).

---

## 5. Verification of Role B's Native Harbor 0.28.0 Receipts

Verified directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps confirm both runs started at `2026-12-30T14:46:12Z` / `14:46:44Z`, strictly after the final edit to `tasks/.../tests/workload.py` at `14:46:04Z`, and share identical `task_checksum = bc0627d982b85b6cfd7fc38483a2210d94806460a138a2bcd40a6013f3ab0d9e`):

| Run | Trial ID | `reward.txt` | `exception_info` | `reward_valid` | Cases Passed | Wall Time | Peak RSS |
|---|---|---:|---|---|---:|---:|---:|
| **Oracle** | `bme-245-pnas-stim1-transmembrane__kfjNhvF` | **`1.0`** | `null` | `true` | **`71 / 71`** | `10.455 s` | `183.2 MiB` |
| **Nop** | `bme-245-pnas-stim1-transmembrane__KgHHyRV` | **`0.0`** | `null` | `true` | `20 / 71` | `0.954 s` | `182.6 MiB` |

Oracle pooled metrics (`verifier/results.json`):
- `commitment`: `0.014600 <= 0.0180` (`+18.89%`)
- `neighbor_diff`: `0.004607 <= 0.00700` (`+34.19%`)
- `equilibrium`: `0.054608 <= 0.0740` (`+26.21%`)
- `shooting_concentration`: `0.277406 <= 0.332` (`+16.44%`)
- `reactive_coverage`: `0.237546 <= 0.334` (`+28.88%`)

---

## 6. Independent Ground-Truth & Contract Spot-Checks

1. **Reversible CTMC Physics (`tests/workload.py` `solve_ctmc` & `directed_rates` vs `CONTRACT.md`)**:
   - Verified exact detailed balance $\exp(-F_a) k_{a\to b} = \exp(-F_b) k_{b\to a} = D_{ab}\exp(-\frac{1}{2}(F_a+F_b))$ on both radial (`0/1`) and periodic column (`2/3`) edges, zero radial out-of-grid counts (`counts[0,:,0]=0`, `counts[-1,:,1]=0`), and exact harmonic linear system $\sum_{b\sim a} c_{ab}(p_a - p_b)=0$ with $p=0$ at row `0` and $p=1$ at row `N-1` (residual checked `<= 1e-10`).
2. **Metric Formulas & Edge Set (`tests/grade.py` `_compute_window_sq_losses` vs `CONTRACT.md`)**:
   - Verified `|E| = (N-1)M + (N-2)M = (2N-3)M`, boundary zero-padding of `e`, unscaled radial (`np.diff(e, axis=1)`) and periodic interior column (`np.roll(e[:,1:-1,:], -1, axis=2) - e[:,1:-1,:]`) differences, exact Hellinger / split-concentration formulas, RMS aggregation over 384 (pooled) and 32 (per-regime) windows, and inclusive `val <= lim` comparison without rounding.
3. **Byte-Exact Frozen Hashes & Anti-Bypass Probe (`tests/grade.py` `_check_frozen_files`, `_run_invariants_probe`)**:
   - Independently recomputed SHA-256 digests and prefix byte lengths for all 5 staged files (`driver.py`, `core/__init__.py`, `core/trainset.py`, and `# === EXTENSION ===\n` prefixes of `core/rcmodel.py` and `core/selector.py`) — 5/5 exact match.
   - Confirmed clean-subprocess staging strips `/workspace` from `sys.path`, verifies base-method integrity/non-shadowing, and checks `(K, 1)` subset/repeat `_log_prob` consistency in full accordance with `CONTRACT.md`.

---

## Final Decision

All mandatory iron-law, real-systems authenticity, anonymity, anti-shortcut, fairness, and Harbor 0.28.0 receipt checks pass with **0 real defects** and **`score = 95`**. Approved: **`ready_for_luna`**.
