# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-143-iclr-bw-glyco-physiology-first-cau`

**Verdict: `ready_for_luna` | Score: 96 / 100 | Real Defects: 0**

All prior Role B blockers (`B-REPORT.md`, `B-STATUS.json`, independent wrong controls, and native Harbor 0.28.0 `oracle`/`nop` receipts) have been completely resolved. Full independent audit across paper/repo grounding, anonymity hygiene, real-BME-systems authenticity, anti-shortcut & fairness verification, and Harbor 0.28.0 receipts passes with zero defects.

---

## 1. Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

- **Publication Year**: `seed_spec.json` records `pub_year = 2026` (within `2025–2026`). Note: `PROVENANCE.md` transparently documents that while the seed venue is listed as ICLR 2026, the 21-page manuscript is a December 2026 preprint; this satisfies the 2025–2026 grounding requirement.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-143-iclr-bw-glyco-physiology-first-cau/paper.txt`: exists on disk, **75,923 characters** (`77,244` bytes, `>> 14,000` char floor).
  - `authoring/bme-143-iclr-bw-glyco-physiology-first-cau/paper.pdf`: exists on disk, valid **PDF 1.5** (`248,812` bytes, 21 pages, SHA-256 `dd61e6b7efdfc47c9c945266cdd44a012eee3f4479d9047dc25bc1d76e8efe47`).
- **Provenance Crosswalk**: `PROVENANCE.md` explicitly maps paper sections and equations (§2 Eq. (1)–(6), §3.1–3.4 Eq. (7)–(9), §5.1 Eq. (10), §5.2–5.5 Prop. 1, §6.1–6.6 Tables 7–14) to concrete upstream files (`t1d-unified/src/cid_meal_observer.py`, `metrics.py`, `conformal_mpc.py`, `controller.py`, `sim_harness.py`, plus `t1d-control/src/*` and `t1d-forecast/src/*`).
- **Official Upstream Repository & Critical-Path Integration**:
  - `upstream-repo/` exists with `git rev-parse HEAD == 75735f87ae91fcf9768663ac1c97f29ae6856a6e`, matching `seed_spec.json:head_sha` exactly.
  - Direct file comparison confirmed `environment/physiology.py` retains the upstream 7-state RK2 midpoint physiological ODE kernel (`physio_step_rk2`) and clinical prior (`UnifiedPhysioParams.from_clinical` → `PhysioParams.from_clinical`) from `upstream-repo/t1d-unified/src/cid_meal_observer.py` (with provenance docstrings stripped and `cache=False` for read-only isolated execution), and `tests/bench.py` directly uses the upstream `magni_risk_array` from `upstream-repo/t1d-unified/src/metrics.py` and drives both the closed-loop plant and counterfactual branches via `physio_step_rk2`.
  - Role B independently verified `standalone_bypass == 0.0` (33/72 checks passed, failing 14/15 families and 12/12 regimes).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- Ran a comprehensive case-insensitive scan across the entire `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/` directory for:
  - Paper title/slug/author/venue/repo markers (`bw-glyco`, `bw_glyco`, `glyco`, `theo`, `coleman`, `bespokeworks`, `c1theo`, `iclr`, `arxiv`, `biorxiv`, `doi.org`, `github.com`, `gitlab.com`, `huggingface`, `http://`, `https://`, `simglucose`, `cid_meal_observer`, `conformal_mpc`, `unifiedphysioparams`);
  - Local usernames, hostnames, internal groups, shared paths, and domestic mirrors (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Result: **ZERO leaks (`ZERO_LEAKS_FOUND`)**.
- Zero symlinks in `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/`, and no task-root `README.md`.
- `task.toml` sets `author_name = "BME-Bench"`, has no `[verifier.environment]` section, and configures `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Genuine closed-loop Type 1 diabetes physiological state-estimation, counterfactual prognosis, and safety-constrained automated insulin infusion benchmark built around the upstream 7-state ODE (2-compartment subcutaneous insulin, remote insulin action, plasma glucose, interstitial glucose, 2-compartment gut absorption with Michaelis-Menten glucose-dependent sensitivity $\phi(G_p)$ and renal excretion; 5 RK2 substeps per 5-minute step). Each of 288 causal decisions modifies the downstream plant trajectory and subsequent CGM readings under AR(1) correlated noise, consecutive dropouts, abrupt sustained sensor offsets, unannounced/misreported meals, overlapping snacks, and time-varying insulin sensitivity. Not an offline stdin/stdout puzzle or black-box `model.fit()` wrapper.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, pins `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, and makes zero network requests.
  - Combined parent + worker peak RSS in Harbor oracle verification is **401.24 MiB** (parent `153.14 MiB` + worker `248.09 MiB`), well under the `3 GiB` (`3072 MiB`) cap and explicitly gated by `memory_budget_3gib`.
  - 100% offline deterministic execution verified via 12/12 reverse-order bit-identical float64 replay digest (`ac9ca4c1871026f8...`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination (PASS)

- **Isolation & Anti-Tamper**: Hidden scenarios run in the parent process (`chmod 700 /tests`); candidate code is copied to a temporary directory and executed inside an isolated `python3 -IB` subprocess as `uid=65534, gid=65534` over a binary `<7d`/`<2d`/`<4d` stdin/stdout pipe. Verified exact SHA-256 digests of `physiology.py` and fixed prefixes of `observer.py`/`controller.py` in `tests/bench.py` match the files on disk, and verified `co_firstlineno` checks in `tests/worker.py` (`Observer.__init__=7`, `reset=11`, `inject_announced_meal=17`; `Controller.__init__=16`, `act=25`) match AST line numbers exactly.
- **No Recipe Leak & Clean Oracle**: `CONTRACT.md` specifies the physical model, units, timing, bounds, and exact scoring without leaking closed-form observer/controller recipes. `solution/solve.sh` only truncates `observer.py` and `controller.py` at `    # BEGIN implementation` and appends `solution/observer.inc` and `solution/controller.inc`; zero reads of `/tests/`.
- **Ground-Truth Spot-Check (`tests/bench.py` vs `environment/CONTRACT.md`)**:
  1. **Population & Stressor Bounds (`scenario()`)**: Verified all sampled ranges lie strictly inside `CONTRACT.md` bounds (`bw ∈ [34,96] ⊂ [25,110]`, `tdi ∈ [16.3,72.0] ⊂ [12,85]`, `cr ∈ [5.9,32.9] ⊂ [5,40]`, `basal ∈ [0.0044,0.026] ⊂ [0.003,0.035]`, `tau_i ∈ [40,59] ⊂ [35,70]`, `tau_int ∈ [7,17] ⊂ [5,20]`, `tau_m ∈ [22,46] ⊂ [20,55]`, `si ∈ [0.73,1.27] ⊂ [0.70,1.30]`, meal report error within `[-28%, +36%] ⊂ [-40%, +40%]`, and snack timestamps never collide with main meals or exceed `N=288`).
  2. **Causal Timing, Counterfactual Targets & Metrics (`episode()`, `scores()`)**: Confirmed CGM is sampled *before* boundary meal injection (`x[5] += meals[k] / p.tau_m`, equivalent to `C * k_carb / tau_m`), both 12-step basal and 24-step zero-rate counterfactuals start *after* current intake with frozen sensitivity `s = si[k] * f`, pinball loss uses `max(0.1 * tail, -0.9 * tail)` with `tail = Q - q`, Magni risk uses `10 * (3.5506 * (ln(B)^0.8353 - 3.7932))^2`, slew uses `(u - prev) * 5 * F` with `prev` initialized to `u_basal`, and bounds enforce `0 <= u <= 48/(5*F) + 1e-12` and global `B ∈ [85.0, 315.0]` on 5-minute endpoints.
  3. **Thresholds & Oracle Headroom**: `POOL = [4.62, 22.8, 2.14, 2.40, 1.90]` and `LOCAL = [6.90, 27.5, 2.81, 2.99, 2.25]` match `CONTRACT.md` verbatim. Oracle pooled headroom on `KEY = 847291` is `17.81%–19.87%` across all 5 continuous metrics (`>= 15%`), worst-regime headroom is `19.11%–25.44%`, and safety margins are `+17.90 mg/dL` (low) and `+63.01 mg/dL` (high).
- **Independent Wrong-Control Receipts (`authoring/.../b-controls/results/`)**: Directly verified all 5 Role B control result JSONs and `reward.txt` files on disk, plus inspected `strong_competent_baseline` and `standalone_bypass` source code:
  - `nop`: `reward=0.0`, `20/72` passed, `14/15` families (`12/12` regimes) failed.
  - `standalone_bypass` (EWMA + linear trend + PID ignoring `physio_step_rk2`): `reward=0.0`, `33/72` passed, `14/15` families (`12/12` regimes) failed.
  - `method_override_bypass`: `reward=0.0`, `1/72` passed, rejected at startup by `worker.py`.
  - `decoupled_static`: `reward=0.0`, `22/72` passed, `13/15` families (`12/12` regimes) failed.
  - `strong_competent_baseline` (clean 7-state finite-difference EKF with Huber jump gating + EWMA SI + Numba 36-step dual-SI Magni-risk receding-horizon MPC): `reward=0.0`, `37/72` passed (passing `basal60_rmse` `22.792 <= 22.8` and `dose_slew` `0.777 <= 1.90` across all 12 regimes), yet failing `14/15` families (`12/12` regimes) on plasma reconstruction, suspension downside pinball, Magni risk, and `[85, 315]` safety.

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run)

Directly inspected Role B's Harbor 0.28.0 job directories under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`, confirming both runs executed *after* `tests/` was frozen (`2026-12-30 07:20:37 +0800`):

| Harbor Job | Trial Dir | `reward.txt` | `exception_info` | `verifier/results.json` | Elapsed | Combined Peak RSS |
|---|---|---:|---|---|---:|---:|
| `bme-143-iclr-bw-glyco-physiology-first-cau-oracle` | `bme-143-iclr-bw-glyco-physiology__FAewq78` | **1.0** | `null` | `72/72` pass (`0` fail), 15 families, `seed=847291`, `replay OK` | 25.144 s | 401.24 MiB |
| `bme-143-iclr-bw-glyco-physiology-first-cau-nop` | `bme-143-iclr-bw-glyco-physiology__CkygK4c` | **0.0** | `null` | `20/72` pass (`52` fail), 15 families, `seed=847291`, `replay OK` | 3.156 s | 299.82 MiB |

Timeout margin is `600s / 25.144s = 23.9x` (`>> 4x`).

---

## Final Score & Decision

- **Score**: **96 / 100** (minor non-defect note: seed lists venue as ICLR 2026 while manuscript is a Dec 2026 preprint, transparently disclosed in `PROVENANCE.md`).
- **Status**: `ready_for_luna` (`0` real defects).
