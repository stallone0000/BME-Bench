# Role B Blind Independent Grader & Verification Report — `bme-165-miccai-dyna3dgr-4d-cardiac-motion`

## 1. Blind Pre-Check, Authenticity Audit & Role C Repair Summary
- **Strict Blind Independence**: Original independent hidden verifier (`tests/test.sh`, `tests/grader.py`, `tests/worker_runner.py`, `tests/generator.py`, `tests/ref/ref_kernel.cpp`) was designed strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`.
- **Role C Repair (`needs_b_repair` -> resolved)**: Fixed the uncontracted false-negative bug in `F7_native_kernel_exactness / native_library_used_in_fit`:
  - Previously, `tests/grader.py` required both `render_calls >= 12` AND `backward_calls >= 12` during `motion.fit(case, lib)`, which falsely penalized contract-compliant solvers that extend `discretize_grid.cpp` with a custom C++ symbol (e.g., a Gauss-Newton `linearize` kernel built on `grid.hpp`) and do not call first-order `lib.backward` inside `motion.fit` (even after repairing `extern "C" void backward(...)` exactly).
  - Replaced direct attribute mutation in `tests/worker_runner.py` with a transparent `_TrackedLib` / `_TrackedFn` proxy around the compiled `ctypes.CDLL` that counts invocations of `render`, `backward`, AND any custom exported `extern "C"` symbol (via attribute or `__getitem__` access, preserving `argtypes`/`restype` and private attribute caching while keeping the raw `lib` untouched for post-fit native verification).
  - Updated `native_library_used_in_fit` in `tests/grader.py` to require genuine compiled native library usage on every sequence (`total_native_calls = render_calls + backward_calls + custom_calls >= 12` and `seqs_with_native == 12`), while keeping `rotated_gaussian_probe_and_immutability` and `all_84_fitted_frames_forward_backward` as the strict `1e-8 * (1 + |ref|)` exactness gates for BOTH `render` and `backward`.
  - Verified two targeted regression probes (`render` + custom C++ symbol with `backward_calls == 0`, and custom-symbol-only with `render_calls == 0, backward_calls == 0`): both passed all 4 `F7_native_kernel_exactness` checks cleanly (`compile_and_import`, `native_library_used_in_fit`, `rotated_gaussian_probe_and_immutability`, `all_84_fitted_frames_forward_backward`).
- **Day-1 Anonymity & Zero Provenance Leaks**: Re-verified zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror strings across the entire `tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/` tree. The upstream MIT copyright notice in `LICENSE`, `grid.hpp`, and `discretize_grid.cpp` remains intact.
- **Base Image & Runtime Contract**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64` with default `root` user, offline CPU stack (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`).

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Harbor 0.28.0 Main-Container Execution**: `tests/test.sh` runs inside the main container after agent exit, sets single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), cleans temporary directories via `trap cleanup EXIT`, enforces a `580 s` watchdog, handles crashes/timeouts cleanly, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **Fresh Isolated Unprivileged Execution**: `tests/grader.py` copies ONLY `/workspace/discretize_grid.cpp`, `/workspace/motion.py`, and clean verified copies of `grid.hpp` and `native.py` from `/tests/ref/` into a temporary directory owned by `nobody`, compiles `grid.so` once via `native.compile_grid()`, and executes `motion.fit(case, tracked_lib)` and native forward/backward checks (on raw `lib`) inside an unprivileged `nobody` worker (`tests/worker_runner.py`). Ground truth and the independent C++17 reference kernel (`tests/ref/ref_kernel.cpp`) remain isolated in a root-only directory.
- **8 Verification Families (21 Checks Total)**:
  1. `R1_healthy_torsion_mixing` (2 sequences): Vigorous healthy systolic contraction, radial thickening, basal-apical torsion, mild slice-varying exposure mixing (`Q = 0.818`, activating tight `Q`-scaled ceilings).
  2. `R2_severe_temporal_mixing` (2 sequences): Heavy 4-tap slice-varying exposure mixing with asymmetric phase lag and cyclic wraparound on non-uniform cardiac phase grids (`Q = 0.580–0.581`).
  3. `R3_missing_planes_inpainting` (2 sequences): 11–12 whole missing planes including consecutive systolic mid-wall slabs + block/random dropouts + asynchronous width lag + respiratory translation (`Q = 0.645–0.652`).
  4. `R4_impulsive_spikes_ghosts` (2 sequences): High-rate sparse impulsive contamination (`1.8%–2.6%`, `±1.6–1.9`) + 5–6 strong circularly shifted in-plane ghost replicas (`alpha = 0.20–0.26`, `Q = 0.818`).
  5. `R5_regional_infarct_dyssynchrony` (2 sequences): Localized ischemic hypokinesis, phase delay (`0.15–0.16 s`), paradoxical outward systolic bulging, remote compensatory hyperkinesis, and ~12% noisy ED `peak` priors (`Q = 0.689`).
  6. `R6_combined_clinical_stress` (2 sequences): Combined large respiratory translation, large non-rigid deformation, regional dyssynchrony, non-uniform timing, temporal mixing, missing planes, spikes, and ghost replicas (`Q = 0.614–0.618`).
  7. `F7_native_kernel_exactness` (4 checks): Clean compile/import; anti-bypass verification (`native_library_used_in_fit`, requiring `>= 1` compiled native symbol call on `lib` per sequence across all 12 sequences); synthetic rotated-Gaussian probe verifying all 9 independent precision derivatives, exact integer boundary support invariance, empty FOV intersection, and input immutability; and exact `1e-8 * (1 + |ref|)` forward/backward verification across all `12 × 7 = 84` fitted frames using exact contract cotangent `cine[t] - ref_rendered[t]`.
  8. `F8_contract_safety_sla` (5 checks): Regular workspace files & intact supplied `grid.hpp`/`native.py`; ED anchor (`d[0]==0, s[0]==1`), box bounds (`d in [-14,14]`, `s in [0.55,1.60]`, `a in [0.04,1]`), diffeomorphic volume guard (`J in [0.40,1.60]`), and `case` input immutability; determinism (`max_diff <= 1e-12`); peak RSS `<= 3072 MiB`; and pooled 12-sequence arithmetic mean ceilings on all 5 continuous axes.

## 3. Discrimination Control Matrix (`b-controls/`, Re-Verified Post-Repair)
All 5 independent wrong controls scored `0.0` overall, with `ctrl1_nop` and `ctrl2_standalone_bypass` failing `native_library_used_in_fit` (`0` native calls) and both strong competent baselines failing 7 distinct hidden families:

| Control | Description | Reward | Checks Passed | Families Failed | Native Calls (R / B / C) | Verify Time |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `5/21` | `8/8` | `0 / 0 / 0` (FAIL) | `1.20 s` |
| `ctrl2_standalone_bypass` | Fixed C++ kernel, pure-Python COM bypass ignoring `lib` | `0.0` | `7/21` | `8/8` | `0 / 0 / 0` (FAIL) | `1.43 s` |
| `ctrl3_decoupled_naive` | Fixed C++ kernel, frame-by-frame L2 `d`-only (ignores `mix`, `s`, `a`, outliers) | `0.0` | `8/21` | `7/8` | `3,716 / 3,716 / 0` (PASS) | `8.95 s` |
| `ctrl4c_strong_competent_tuned` | Fixed C++ kernel, scaled 2-stage joint `(d,s,a)` L-BFGS-B + exact `mix` adjoint + Huber loss + spatial Laplacian + temporal smoothness | `0.0` | `8/21` | `7/8` | `19,803 / 19,803 / 0` (PASS) | `49.80 s` |
| `ctrl4d_strong_pseudohuber_gp` | Fixed C++ kernel, multi-stage annealed pseudo-Huber + exact `mix` adjoint + spatial GP prior + 2nd-order non-uniform temporal smoothness | `0.0` | `10/21` | `7/8` | `20,447 / 20,447 / 0` (PASS) | `37.40 s` |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`, Post-Repair)
- **Harbor `oracle`**: `reward = 1.0`, `21/21` checks passed, `0` Harbor exceptions, verifier elapsed `47.856 s` (total job `1m 5s`, timeout budget `600.0 s = 12.54×` verify time `>= 4×`), peak RSS `84.83 MiB` (`<= 3072 MiB`), determinism `max_diff = 0.0`, native calls `25,165` render + `25,165` backward + `0` custom (`50,330` total across `12/12` sequences), 84-frame native max relative error ratio `2.45e-7` (`<= 1.0`).
- **Harbor `nop`**: `reward = 0.0`, `5/21` checks passed (`16` failed), `0` Harbor exceptions, verifier elapsed `1.256 s` (total job `18s`), native calls `0 / 0 / 0` (`FAIL`).

### Oracle Pooled & Binding Continuous SLA Headroom Table
Every single one of the 65 continuous SLAs (5 pooled means + 60 individual effective ceilings) clears `>= 15%` oracle headroom (minimum individual headroom: **`17.44%`** on `R4_spikes_ghosts_A / reconstruction`):

| Axis | Pooled Ceiling | Oracle Pooled Mean | Oracle Headroom | `ctrl4c` Pooled | `ctrl4d` Pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Material tracking (mm) | `0.1065` | `0.03884` | `+63.53%` | `0.10889` (`-2.24%`) | `0.06691` (`+37.17%`) |
| Width | `0.00745` | `0.003309` | `+55.58%` | `0.01163` (`-56.15%`) | `0.00580` (`+22.14%`) |
| Volume ratio (`J`) | `0.00690` | `0.001914` | `+72.27%` | `0.00605` (`+12.27%`) | `0.00335` (`+51.41%`) |
| Reconstruction (binding) | `0.00183` | `0.001363` | `+25.50%` | `0.00375` (`-104.91%`) | `0.00238` (`-30.30%`) |
| Velocity (mm/s) | `0.640` | `0.3038` | `+52.53%` | `1.0597` (`-65.58%`) | `0.5724` (`+10.57%`) |

## 5. Docker Hygiene & Verdict
- Temporary verification image `bmebench-b-bme-165-miccai-dyna3dgr-4d-cardiac-motion:verify` removed (`docker rmi -f`; confirmed `0` leftover `bme-165`/`dyna3dgr` images).
- All control scripts and logs stored exclusively under `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/b-controls/`.
- **Verdict**: `ready_for_c`.
