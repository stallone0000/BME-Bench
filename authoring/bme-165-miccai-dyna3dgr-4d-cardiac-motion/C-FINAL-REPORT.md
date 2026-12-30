# Role C Final Gate Adjudication Report — `bme-165-miccai-dyna3dgr-4d-cardiac-motion`

- **Task ID**: `bme-165-miccai-dyna3dgr-4d-cardiac-motion` (`T03_MIC`, `imaging-gpu`, `gpus = 0` CPU-only)
- **Round**: `0` (`sol62_medium_x1`)
- **Final Gate Verdict**: **`needs_b_repair`** (`difficulty_gate_valid = false`)
- **Harbor Receipts**: `oracle = 1.0`, `nop = 0.0`, `gpt-6.2-sol medium = 0.0` (false negative due to uncontracted grader check)

---

## 1. Harbor `gpt-6.2-sol medium` Trial Forensics (FALSE-NEGATIVE GRADER BUG)

Inspected trial `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-165-miccai-dyna3dgr--r0-a1-1798599213/bme-165-miccai-dyna3dgr-4d-cardi__bUB8FW4`:
- **Execution Hygiene**: Clean Harbor execution (`exception_info = null`, `reward_valid = true`, `108` turns, `74` command executions, `elapsed_sec = 1125.7 s`, verifier `elapsed_sec = 90.328 s`, zero `/tests` or `/solution` access, zero network/proxy errors).
- **Verifier Result (`verifier/results.json`)**: **`20 / 21` checks PASSED**, **`1 / 21` FAILED**.
  - **All 12 clinical sequences (`R1`–`R6`) PASSED** with all safety/ED/Jacobian (`J in [0.7576, 1.0]`) invariants intact.
  - **All 5 pooled 12-sequence accuracy ceilings PASSED**, beating Role A's L-BFGS oracle on every single axis:

| Axis | Pooled Ceiling | Oracle Pooled | `gpt-6.2-sol` Pooled | `gpt-6.2-sol` Headroom |
| --- | ---: | ---: | ---: | ---: |
| Material tracking (mm) | `0.1065` | `0.03884` | **`0.03685`** | **`+65.40%`** |
| Width | `0.00745` | `0.003309` | **`0.002577`** | **`+65.41%`** |
| Volume ratio (`J`) | `0.00690` | `0.001914` | **`0.001794`** | **`+73.99%`** |
| Reconstruction | `0.00183` | `0.001363` | **`0.001064`** | **`+41.85%`** |
| Velocity (mm/s) | `0.640` | `0.3038` | **`0.2986`** | **`+53.35%`** |

  - **All native exactness, safety, determinism, and resource checks PASSED**:
    - `rotated_gaussian_probe_and_immutability`: PASS (`render_max_abs = 0.0`, `backward_max_abs = 7.11e-15`, `backward_max_ratio = 1.33e-7`, `inputs_immutable = true`).
    - `all_84_fitted_frames_forward_backward`: PASS (`frames_checked = 84`, `render_max_ratio = 0.0`, `backward_max_ratio = 4.39e-7`).
    - `workspace_files_intact`: PASS; `bounds_ed_jacobian_and_input_immutability`: PASS; `determinism`: PASS (`max_diff = 0.0`); `memory_budget_3gib`: PASS (`peak_rss_mb = 358.59 <= 3072.0`).

### Root Cause of the Single Failure
The **only** failing check was `F7_native_kernel_exactness / native_library_used_in_fit` (`tests/grader.py` lines 253–260):
```python
add_check(
    "F7_native_kernel_exactness", "native_library_used_in_fit",
    (rcalls >= n_seqs and bcalls >= n_seqs),
    {"render_calls": rcalls, "backward_calls": bcalls, "min_required": n_seqs},
)
```
In this trial, `render_calls = 1890`, `backward_calls = 0`, `min_required = 12`.

Inspecting `agent/codex.txt` confirms why `backward_calls == 0`:
1. `gpt-6.2-sol` **did** repair `extern "C" void backward(...)` in `discretize_grid.cpp` (verified exact across the rotated-Gaussian probe and all 84 fitted frames).
2. `gpt-6.2-sol` **did not** bypass the native C++ library: inside `discretize_grid.cpp`, it legitimately added a second exported C++ function `extern "C" void linearize(...)` built directly on `compute_intensity_forward_kernel` from `grid.hpp` to assemble the Gauss-Newton Jacobian in control/contrast coordinates in C++, and invoked `native.render(self.lib, ...)` (`1,890` calls) + `self.lib.linearize(...)` inside `motion.fit(case, lib)` to run a second-order Gauss-Newton solver.
3. Neither `instruction.md` nor `environment/CONTRACT.md` requires `motion.fit(case, lib)` to call `lib.backward`. The contract only requires retaining the `render`/`backward` C ABI, extending `discretize_grid.cpp`, keeping `grid.hpp`/`native.py` intact, and passing native forward/backward verification on every fitted frame.

Penalizing a superior, contract-compliant C++ Gauss-Newton solver for not calling first-order `lib.backward` inside `motion.fit` is an **uncontracted hidden grader trap**.

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity Audit (PASS)

- **Full-Text 2025 Paper**: `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/paper.txt` (`27,859` chars `>= 14,000`) and `paper.pdf` (`2,597,493` bytes, valid `%PDF-1.5` with `%%EOF`) verified for MICCAI 2025 (`arXiv:2507.16608v1`).
- **Official Upstream Repo**: `upstream-repo/` exists at verified HEAD `0f3b9a515b3654057fe83ee2a5610e55fa1af732`.
- **Provenance Ledger**: `PROVENANCE.md` maps Paper §2–§3, Fig. 1, Eqs. (1)–(7), Tables 2–4 to upstream repo files (`scene/gaussian_model.py`, `utils/discretize_grid.cu`, `utils/time_utils.py`, `train.py`, etc.).
- **Zero Provenance / Anonymity Leaks**: Recursive case-insensitive scan across `tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/` found **0** matches for paper title, author names, venue (`MICCAI`), arXiv ID, GitHub/repo URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), `labdata`, `/data/shared`, or mirror URLs. Upstream MIT license notice in `environment/LICENSE`, `grid.hpp`, and `discretize_grid.cpp` is preserved cleanly.
- **Native Harbor Baseline Receipts**: `oracle = 1.0`, `nop = 0.0` confirmed.

---

## 3. Required Action (`needs_b_repair`)

1. **Role B (`tests/grader.py` lines 253–260)**: Update `native_library_used_in_fit` so it verifies genuine critical-path usage of the compiled native library (`render_calls >= n_seqs`, or counting any native symbol called on `lib`) without requiring `backward_calls >= n_seqs` inside `motion.fit` (keeping `rotated_gaussian_probe_and_immutability` and `all_84_fitted_frames_forward_backward` as the strict `backward` verification gates). Note that pure-Python bypasses (`ctrl2_standalone_bypass`, `ctrl1_nop`) have `render_calls == 0` and still fail `native_library_used_in_fit` as well as all clinical families.
2. **Re-verify & Re-gate**: Re-run Role B's controls and Harbor `oracle`/`nop` receipts, then re-run `sol62_medium_x1`. Because `gpt-6.2-sol medium` cleared 20/21 checks with `+41.85%` to `+73.99%` pooled headroom on all 5 axes, expect `1/1` solve after the grader fix—at which point genuine biomedical/algorithmic difficulty hardening (Role A) will likely be needed.
