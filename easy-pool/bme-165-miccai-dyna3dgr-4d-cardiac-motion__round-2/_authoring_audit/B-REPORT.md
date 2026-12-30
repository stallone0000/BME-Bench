# BME-Bench v1.0 Role B Independent Verification Report (Round 2)

- **Task ID**: `bme-165-miccai-dyna3dgr-4d-cardiac-motion`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu` (offline CPU, 2 CPUs, 4096 MiB RAM, `gpus = 0`)
- **Status**: `ready_for_c`

---

## 0. Blind Pre-Check & Authenticity Audit

1. **Public Inventory & Zero Provenance Leaks**:
   - All 10 SHA-256 digests of `instruction.md`, `task.toml`, and `environment/**` match `PUBLIC-HANDOFF.md` byte-for-byte.
   - Zero paper titles, author lists, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, or `environment/**` (the original MIT copyright header in `LICENSE`, `grid.hpp`, and `discretize_grid.cpp` is retained per upstream license).
   - `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets single-threaded BLAS defaults, and verifies `smoke.py` cleanly without leaving `grid.so`.
2. **Real-BME-Systems Authenticity**:
   - Genuine native C++17 volumetric 3D Gaussian rasterization & backward derivative kernel (`grid.hpp`, `discretize_grid.cpp`) paired with an offline 4D cardiac cine MRI inverse problem (`motion.py`) coupling regional electromechanical activation delay, viscoelastic intrinsic shape relaxation, continuous closed-cycle diffeomorphic Jacobian safety, two-pool magnetization-transfer exchange with covariance-dependent tagging visibility, even/odd row-frequency DFT interleaving, receiver gain drift, simultaneous multi-slice (SMS) paired-slice leakage, plane ghosts, sparse impulses, and missing planes/blocks.
3. **Contract Clarity**:
   - `environment/CONTRACT.md` is complete, self-contained, and unambiguous on all formulas, tolerances, safety checks, native probes, and pooled/regime accuracy definitions.

---

## 1. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The Round 2 hidden verifier was designed and implemented strictly from `CONTRACT.md` before inspecting `solution/`:

- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/test.sh): Main-container Harbor 0.28.0 entrypoint (`chmod +x`) with `1180 s` watchdog inside `1200 s` `verifier.timeout_sec`, `trap cleanup EXIT`, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output even on crash/timeout.
- [ref_kernel.cpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/ref_kernel.cpp): Root-only compiled independent C++17 reference `ref_render` and analytical `ref_backward` (supporting independent nonsymmetric 3x3 precision `P`, exact `0.5*(P + P^T) r` center gradient, and zero-peak `exp(power)` without division by zero; verified to `< 5e-10` relative error against centered finite differences).
- [physics.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/physics.py): Independent implementation of kinematics (`U, F, C, G, J, L, Sigma, P, halfbox`), exact closed-cycle continuous cubic determinant check `0.40 <= J(x) <= 1.60` across all `T` segments including `T-1 -> 0` and all interior stationary roots of `J'(x) = 0`, full acquisition forward model, `Q` weighting, and all 5 sequence RMS metrics.
- [generator.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/generator.py): Fixed-seed (`SUITE_SEED = 202612302`) generator producing 3 adversarial native probe sets and 24 physically authentic 4D AHA 18-segment short-axis LV cardiac cine sequences (6 per regime, presented in a deterministic shuffled order so index leaks no regime label).
- [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/worker.py): Unprivileged `nobody` worker running in an isolated temp directory containing only copies of the 4 submission files (`grid.hpp`, `native.py`, `discretize_grid.cpp`, `motion.py`). Compiles `discretize_grid.cpp` once, unlinks `grid.so` after `dlopen` load, monitors public native symbol calls through a closure-backed `_TrackedLib` proxy (blocking `_handle`/`_name` bypasses), verifies input immutability and no stray files, and reports peak `ru_maxrss` over dedicated IPC pipe file descriptors.
- [run_verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/run_verifier.py): Root orchestrator executing 8 verification families (85 mandatory checks total) with `/tests` temporarily restricted to `0700` while the unprivileged worker runs.

### Verification Families (8 Families, 85 Mandatory Checks)

| Family | Checks | Scope |
| --- | ---: | --- |
| `submission_and_interface` | 9 | Regular files, byte-identical SHA-256 of `grid.hpp`/`native.py`, single compile/import, all 24 sequence schema/range/unit-product/immutability/stray-file/`>=1` native-call checks, post-suite determinism repeat (`<= 1e-12`), peak RSS (`<= 3072 MiB`), worker time (`<= 1140 s`). |
| `native_operator_probes` | 3 | Zero peak, nonsymmetric precision, rotated anisotropic elements, exact integer support boundaries (held fixed), empty intersections, multi-record overlap (`<= 1e-8*(1+|ref|)`). |
| `mechanical_safety_and_fitted_native` | 48 | 24 continuous closed-cycle cubic Jacobian safety checks (`0.40 <= J(x) <= 1.60`) + 24 sequence-level native `render` & `backward` checks across all `24 × 7 = 168` fitted equilibrium frames with `cotangent = cine[k] - V_ref[k]`. |
| `regime_exchange` | 5 | 6 sequences stressed with strong 2-pool exchange (`k_fb in [2.2, 3.6]`, `bound in [1.55, 2.0]`, deep tagging `[0.30, 0.42]`) & wide through-plane profiles (`sig_z in [0.72, 0.90]`). |
| `regime_interleaving` | 5 | 6 sequences stressed with severe even/odd row-frequency exposure mismatch & cyclic wrap. |
| `regime_leakage` | 5 | 6 sequences stressed with strong paired-slice SMS leakage (`|folding| in [0.70, 0.98]`, sign-reversing `|l[t]| in [0.15, 0.235]`), 14–18 plane ghosts (`alpha in [0.18, 0.25]`), and ~1.8% sparse impulses (`[0.35, 1.30]`). |
| `regime_dropout` | 5 | 6 sequences stressed with 12–15 missing planes + 8 missing `8×8` blocks and strong heterogeneous regional activation delay (`delta in [0, 0.14] s`). |
| `pooled_accuracy` | 5 | Unweighted arithmetic mean over all 24 sequences on all 5 axes. |

---

## 2. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Both baselines were executed via native `harbor run -e docker`:

- **Harbor `oracle`**: `reward.txt = 1.0`, `85/85` checks passed, `0` exceptions, `worker_elapsed_sec = 108.94 s`, `total_elapsed_sec = 109.58 s` (`verifier.timeout_sec = 1200 s` gives `10.95×` timeout margin, well above `4×`), `peak_rss = 82.23 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `7/60` checks passed (`53` failed), `0` exceptions, `total_elapsed_sec = 2.01 s`.

### Oracle Accuracy & Headroom Table (25 Continuous Checks)

| Scope | Tracking (mm) | Intrinsic Shape | Volume Ratio | Reconstruction | Velocity (mm/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Pooled** | `0.01604 / 0.0293` (0.547, **45.3%**) | `0.001118 / 0.00233` (0.480, **52.0%**) | `0.000774 / 0.00108` (0.717, **28.3%**) | `0.000714 / 0.00118` (0.605, **39.5%**) | `0.0827 / 0.199` (0.416, **58.4%**) |
| **Exchange (Q-RMS)** | `0.00765 / 0.0164` (0.466, **53.4%**) | `0.000551 / 0.00127` (0.434, **56.6%**) | `0.000324 / 0.000595` (0.545, **45.5%**) | `0.000354 / 0.00065` (0.545, **45.5%**) | `0.0378 / 0.107` (0.353, **64.7%**) |
| **Interleaving (Q-RMS)** | `0.00799 / 0.0148` (0.540, **46.0%**) | `0.000471 / 0.00122` (0.386, **61.4%**) | `0.000428 / 0.00054` (0.793, **20.7%**) | `0.000356 / 0.000585` (0.609, **39.1%**) | `0.0454 / 0.110` (0.413, **58.7%**) |
| **Leakage (Q-RMS)** | `0.00812 / 0.0171` (0.475, **52.5%**) | `0.000637 / 0.00136` (0.468, **53.2%**) | `0.000435 / 0.00064` (0.680, **32.0%**) | `0.000375 / 0.00070` (0.535, **46.5%**) | `0.0408 / 0.118` (0.346, **65.4%**) |
| **Dropout (Q-RMS)** | `0.01053 / 0.0170` (0.620, **38.0%**) | `0.000726 / 0.00134` (0.542, **45.8%**) | `0.000472 / 0.00064` (0.737, **26.3%**) | `0.000404 / 0.00068` (0.594, **40.6%**) | `0.0499 / 0.109` (0.458, **54.2%**) |

- **Tightest continuous binding axis**: `Interleaving.volume_ratio` at ratio `0.7933` (**20.7% headroom**, inside the `15%–24%` sweet spot). Every one of the 25 continuous SLA checks has `>= 20.7%` oracle headroom.

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls)

All wrong control scripts and results are stored privately in `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/b-controls/` (`r2_*`). Every wrong control scored **`0.0`**:

| Control | Description | Pass / Total | Reward | Failed Families | Key Pooled Ratios (`U / F / J / V / Vel`) |
| --- | --- | ---: | ---: | --- | --- |
| **Oracle** | Reference solution (`solution/`) via Harbor | **85 / 85** | **1.0** | None | `0.547 / 0.480 / 0.717 / 0.605 / 0.416` |
| **Ctrl 1: `nop`** | Untouched starter workspace via Harbor | 7 / 60 | **0.0** | Interface, Native Probes, all 4 Regimes, Pooled | N/A (0 native calls, broken backward) |
| **Ctrl 2: `standalone-bypass`** | Fixed C++ kernel, pure-Python `fit` ignoring `lib` | 10 / 60 | **0.0** | Interface (`native_calls=0`), all 4 Regimes, Pooled | N/A (blocked by `_TrackedLib`) |
| **Ctrl 3: `decoupled-naive`** | Fixed C++ kernel + `lib` used; per-frame registration ignoring acquisition & temporal couplings | 60 / 85 | **0.0** | All 4 Regimes, Pooled (25/25 accuracy fails) | `135.8 / 30.5 / 401.6 / 171.0 / 76.0` |
| **Ctrl 4a: `strong-no-twopool-no-evenodd`** | Clean bug-free parametric joint L-BFGS + gain + SMS leakage + ghost detection + impulse masking + delay/relaxation, but single-pool T1 & averaged `mix/alternate` | 60 / 85 | **0.0** | All 4 Regimes, Pooled (25/25 accuracy fails) | `17.92 / 24.03 / 37.82 / 38.37 / 12.30` |
| **Ctrl 4b: `strong-full-physics-nonparam`** | Clean bug-free **100% exact full-physics** joint L-BFGS (exact 2-pool exchange + visibility + even/odd DFT interleaving + gain + SMS leakage + ghost refinement + impulse masking + exact adjoints + spatial/temporal smoothness), without parametric delay/relaxation electromechanical model | 62 / 85 | **0.0** | All 4 Regimes, Pooled (**23/25** accuracy fails; passed only `Leakage.V=0.883`, `Dropout.V=0.923`) | `2.029 / 1.253 / 1.247 / 1.086 / 1.321` |
| **Ctrl 5: `r1_winner`** | Archived Round 1 winning `gpt-6.2-sol medium` submission (`a-controls/r1_winner/`) | 60 / 85 | **0.0** | All 4 Regimes, Pooled (25/25 accuracy fails) | `29.26 / 36.35 / 67.94 / 50.21 / 33.35` |

---

## 4. Hygiene & Cleanup Confirmation

- Temporary Docker verification image `bmebench-b-bme-165-miccai-dyna3dgr-4d-cardiac-motion:verify` removed (`docker rmi -f`).
- Zero orphaned containers remaining.
- `tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/environment/**`, `instruction.md`, and `task.toml` remain byte-identical to `PUBLIC-HANDOFF.md`.
