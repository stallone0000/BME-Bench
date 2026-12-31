# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-255-neurips-from-articulated-kinematic` (Round 2)

- **Task ID**: `bme-255-neurips-from-articulated-kinematic` (`T09_BRB`, stack: `physics-robotics`)
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Real Defects**: **`0`**

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Evidence | Result |
|---|---|---|
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2026`, venue `NeurIPS`, `arXiv:2605.08712v3` | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` resolves cleanly on disk: **`150,648` bytes** | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` resolves to `9.9 MiB` valid `%PDF-1.7` (`PDF document, version 1.7`) | PASS |
| Official `upstream-repo/` + exact `head_sha` | `git rev-parse HEAD` = `3e6730dde8ef0e5a02736f47628e75f7cf5bef17` (matches `seed_spec.json` and `PROVENANCE.md` `https://github.com/arlo0o/kvlr`) | PASS |
| `PROVENANCE.md` section/equation -> repo mapping | Explicitly maps §3.2 Eq 1 / C.3 Eqs 25–29 to `KVLR/utils/action_utils.py:338–577` (`_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, `build_camera_intrinsic`), §4/D.2–D.6, §5/C.1, §§3.3–3.5 | PASS |
| Substantive source-code integration on critical path | Direct diff against `upstream-repo/KVLR/utils/action_utils.py:338–577` confirms `_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, and `build_camera_intrinsic` are adapted directly into `environment/action_utils.py` (`9339`-byte frozen prefix, SHA-256 `cbd61db15c9281db70f099b0f80adcf9fae436e90b0a91b67ec57b154ffe2739`) and execute on the mandatory scoring path (`fields(Q,f)`, `fields(X,f)`, `fields(X,f,Q)`). Standalone bypass (`ctrl2b_encoder_bypass`) and operator shadowing (`ctrl2a_operator_shadow`) both score `0.0`. | PASS |

---

## 2. Day-1 Anonymity & Environment Hygiene Audit (PASS)

- **Agent-visible files inspected in full**: `instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/action_utils.py`, `environment/smoke.py`, `environment/LICENSE`.
- **Regex scan across entire `tasks/bme-255-neurips-from-articulated-kinematic/`** for paper title, authors, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`):
  - **Zero matches** in all agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `solution/**`.
  - Only match anywhere in `tasks/` is the non-agent-visible module docstring in `tests/run_verifier.py:1` referencing the task directory ID (`bme-255-neurips-from-articulated-kinematic`), which is hidden from agents (`chmod 700 /tests` during verification).
- **`task.toml` check**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T09_BRB"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **`environment/LICENSE`**: Clean Apache-2.0 text with standard boilerplate placeholder (`[yyyy] [name of copyright owner]`), zero identifying attribution leaks.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Authentic Biomedical Engineering Computation**: Genuine articulated robotic needle-driver inverse tracking and surgical visual-control field synthesis grounded in the upstream Apache-2.0 skeleton motion/rendering pipeline. The solver (`solution/tracker.py`) performs physically grounded multi-sensor fusion on CPU:
  1. Shared multi-channel telemetry jump detection/removal (`clean_bus`, Woodbury rank-1 innovation scoring);
  2. Joint wrist-clock synchronization (`Lw in [-3, 3]`) and rotating tool-registration lever-arm (`[R(t) - R(0)] h`) IRLS estimation with stale-packet protection (`sync_wrist`);
  3. Per-camera jaw-tip swap disambiguation (`3 <-> 4`), unmarked camera queue burst reassociation (`delay in {1, 2, 3}`), robust outlier rejection, and exact Schur-complement marginalization of heteroscedastic per-view 2D digital stabilization shifts (`observe`);
  4. Banded Gauss-Newton MAP trajectory smoother (`solveh_banded`) with dense-border Schur complement jointly solving for the `(T, 9)` articulated pose, wrist lever arm `h`, distal coupling `M`, wrist-bend cable coupling `B`, and distal clock lag `Ld in [-3, 3]` (`fit`).
- **Dockerfile & Runtime Spec**:
  - Uses authorized `FROM bmebench-base-physics-robotics:arm64`.
  - Retains default `root` user for Harbor Codex compatibility; verifier drops to unprivileged `nobody` worker subprocess with `/tests` set to `0700`.
  - Deterministic 2-thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), 100% offline, peak RSS `79.4 MiB <= 3072 MiB`.
- **Oracle Integrity**: `solution/solve.sh` strictly preserves the `# === TRACKING EXTENSION ===` prefix via `sed -i '/^# === TRACKING EXTENSION ===/q' action_utils.py` and appends `tracker.py`. Zero reading of `/tests/`, zero cross-clip state (`max_abs_diff = 0.0` on reverse-order repeats).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **Not Self-Fuzzable / No Recipe Leak**: Joint non-linear stereo + dual-clock coupled cable/lever-arm estimation under heteroscedastic image stabilization, queue bursts, jaw swaps, and outages is neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem. `CONTRACT.md` specifies exact geometry, observation models, bounds, and scoring equations without leaking any closed-form solver algorithm.
- **Fairness & Oracle Headroom**: Every tested invariant, physical bound, probe perturbation, and SLA ceiling in `tests/` matches `CONTRACT.md` verbatim. All 25 continuous SLA axes have `>= 22.81%` oracle headroom (min `22.81%` on `pooled_acceleration`, max `40.24%` on `combined_joint`) — well above the `15%` minimum. Zero host-load microbenchmarks; verifier wall time is `48.05 s` vs `480 s` wall budget (`10.0×` margin) and `600 s` Harbor verifier timeout (`12.5×` margin).
- **Verified Wrong-Control Discrimination (`authoring/.../b-controls/r2/results/*.json`)**:
  - `ctrl1_nop`: **0.0** (`8/46` pass) — fails F2–F8.
  - `ctrl2a_operator_shadow`: **0.0** (`18/46` pass) — caught immediately by F1 (`supplied_operators_unmodified`).
  - `ctrl2b_encoder_bypass`: **0.0** (`19/46` pass) — fails F2, F3 (`probe_optical_x_response`), and F4–F8.
  - `ctrl3_decoupled_naive`: **0.0** (`20/46` pass) — fails F2 and all 25 SLA metrics (F4–F8).
  - `ctrl4_strong_competent` (Huber-IRLS stereo + jaw swap + dual lag search + Huber `h`/`M`/`B` calibration + quadratic MAP smoother, omitting stabilization shifts, queue bursts, and shared jumps): **0.0** (`21/46` pass) — fails all 25 SLA metrics across all 4 regimes + pooled (`2.9×–9.0×` over ceiling).
  - `ctrl5_r1_winner` (archived Round-1 winning strategy): **0.0** (`21/46` pass, `176.16 s`) — fails all 25 SLA metrics across all 4 regimes + pooled (`2.0×–26×` over ceiling).

---

## 5. Native Harbor 0.28.0 Receipt Verification (PASS — No Redundant Re-Run)

All task file mtimes (`latest: tests/workload.py` at `2026-12-31 10:15:23Z`) strictly precede the Harbor 0.28.0 trial start timestamps (`10:15:30Z` and `10:16:43Z`).

- **Oracle receipt** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-255-neurips-from-articulated-kinematic-oracle/bme-255-neurips-from-articulated__mu3iu5e`):
  - `verifier/reward.txt` = **`1.0`**
  - `result.json`: `exception_info = null`, `verifier_result.rewards.reward = 1.0`, top-level `n_errors = 0`
  - `verifier/results.json`: **`46 / 46` pass** (`0` fail) across all 8 families (`F1`–`F8`), `elapsed_sec = 48.054`, `peak_rss = 79.35 MiB`, optical probe `+3.499776 mm >= 1.5 mm`, encoder outage probe `+6.758379 mm >= 2.0 mm`, all 4 reverse-order determinism repeats `max_abs_diff = 0.0 <= 1e-12`.
- **Nop receipt** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-255-neurips-from-articulated-kinematic-nop/bme-255-neurips-from-articulated__SdaD39k`):
  - `verifier/reward.txt` = **`0.0`**
  - `result.json`: `exception_info = null`, `verifier_result.rewards.reward = 0.0`, top-level `n_errors = 0`
  - `verifier/results.json`: **`8 / 46` pass** (`38` fail; F1 passes, F2–F8 fail cleanly on `NotImplementedError`), `elapsed_sec = 6.79 s`.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Prefix Integrity & Bytecode Fingerprint (`tests/ref_ops.py` vs `environment/action_utils.py`)**: Independently hashed `environment/action_utils.py` through `# === TRACKING EXTENSION ===\n` -> `len = 9339`, SHA-256 = `cbd61db15c9281db70f099b0f80adcf9fae436e90b0a91b67ec57b154ffe2739`, matching `ref_ops.py` constants byte-for-byte.
2. **Raster Field Metrics & Ceilings (`tests/ref_ops.py:score_clip` vs `CONTRACT.md`)**: Confirmed exact match for `fields(Q, f)` vs `fields(X, f)` (semantics) and `fields(X, f, Q)` (six float planes), `S = sem_t > 0`, `A = sem_e > 0`, Part Dice `1 - 2|S ∩ A|/(|S| + |A|)`, true foreground `F = S.any(axis=-1)`, wrist+jaw subset `J = S[..., 1] | S[..., 2]`, float64 promotion before differences, depth ×1000 mm, velocity L2 norm across planes `(2, 3, 4)`, acceleration plane `5`, arithmetic clip/regime/pooled averaging, inclusive `<=` comparison, and all 25 ceilings across Pooled/Transport/Closure/Queue/Combined.
3. **Encoder & Optical Observation Equations (`tests/workload.py` vs `CONTRACT.md`)**: Confirmed exact match for `w(j) = j - 3 - Lw` and `d(j) = j - 3 - Ld` (`Lw, Ld in [-3, 3]`), wrist lever term `[R(w(j)) - R(w(0))] h` (`||h|| in [5, 10]` mm), distal bus `u(d(j)) + M[u(d(j)) - u(d(0))] + B[v(d(j)) - v(d(0))]` (`|M_ij| <= 0.21`, `|B_ij| <= 0.19`, `v` sampled on distal clock `d(j)`), shared row-boundary jumps, non-overlapping single-late-head camera queue bursts (`delay in {1, 2, 3}`, length `6–12`), heteroscedastic per-view 2D stabilization shifts (`0.85–1.45` px / `3.2–5.5` px for `9–17` frames), and per-camera jaw label swaps (`3 <-> 4`) applied after `NaN` masking so visibility swaps with coordinates.
4. **Paired Sensor-Response Probes & Reverse-Order Determinism (`tests/workload.py` & `tests/run_verifier.py` vs `CONTRACT.md`)**: Confirmed `T=40`, zero lag, shared noise realizations, `+3.5 mm` optical X shift threshold `>= 1.5 mm`, `±4.5 exp(-0.5((j-3-20)/3)^2)` mm encoder X bump over optical outage `t=12..27` inclusive evaluated on `t=16..23` inclusive with threshold `>= 2.0 mm`, and 4 reverse-regime-order repeats (`<= 1e-12`).

---

## 7. Final Disposition

All hard gates pass with zero defects. Approved for **`ready_for_luna`** (`score = 96`).
