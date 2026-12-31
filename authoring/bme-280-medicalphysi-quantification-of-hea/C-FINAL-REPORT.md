# Role C Final Gate Adjudication Report — `bme-280-medicalphysi-quantification-of-hea`

- **Task ID**: `bme-280-medicalphysi-quantification-of-hea`
- **Subdomain / Stack**: `T10_TDST` / `physics-robotics` (CPU-only, `gpus = 0`, `linux/arm64`)
- **Round**: 1
- **Gate Mode**: `sol62_medium_x1` (`openai/gpt-6.2-sol`, `reasoning_effort = medium`)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`**
- **Score**: **96 / 100**
- **Verified UTC**: `2026-12-31T10:59:00Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Adjudication (`gpt-6.2-sol medium`)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-280-medicalphysi-qua-r1-a1-1798713691/bme-280-medicalphysi-quantificat__vLwW2i5`
- **Task Checksum**: `d9850cea284e4e7a7b42f12deb1d4327a92e0cbd40277fb248da26f292932cc5` (identical across `gpt-6.2-sol medium`, Harbor Oracle `1.0`, and Harbor Nop `0.0` trials).
- **Execution Validity**: **CONFIRMED VALID**.
  - `result.json`: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`.
  - Agent runtime: `10:41:37Z`–`10:49:43Z` (486 s); verifier runtime: `10:49:44Z`–`10:57:25Z` (461 s); total elapsed `978.51 s`.
  - `agent/codex.txt`: **0** infra/Docker/proxy/API errors. The solver executed 17 real bash command blocks (34 command execution events across 62 turns), built a ~500-line Numba/SciPy causal neck-contour recovery pipeline (`_neck_pose`, `_neck_project`, `_neck_center_grid`, `_neck_fit_ring`, `_neck_profile_system`, `_neck_prior`, `_neck_completion`, `recover`), tested it against a custom 16-case synthetic local harness, profiled and optimized runtime, and verified `python3 smoke.py`, read-only inputs, max grid `(22, 88)`, missing sectors, starter byte hash, and exact repeatability.
- **Verifier Breakdown (`verifier/results.json`)**: **32 / 50 checks passed**, **18 / 50 failed**.
  - **All 7 structural, integrity, edge, determinism & resource checks PASSED**: `submission_starter_integrity`, `worker_startup_and_integrity`, `upstream_metric_equivalence` (`max_diff = 8.882e-16`), `edge_courses_finite` (`5`), `exact_determinism_after_intervening_courses` (`max_abs_diff = 0.0`), `post_run_worker_integrity_and_call_count` (`1465` scans), `peak_rss_budget` (`229.78 MiB <= 3072.0 MiB`), and `suite_time_budget` (`458.82 s <= 1080.0 s`, `max_scan_sec = 4.2723 s <= 25.0 s`).
  - **Passed accuracy checks**: `pooled_detail` (`0.02850 <= 0.0498`), `pooled_area` (`0.14705 <= 0.172`), `pooled_trend` (`0.16674 <= 0.174`), and `skin` on 4 of 6 regimes (`shell_contact`, `eccentric_rings`, `large_setup_motion`, `missing_and_scatter`).
  - **Failed accuracy checks (genuine biomedical engineering & inverse-problem difficulty)**:
    - Pooled: `skin = 0.32517 > 0.286` (-13.70%), `target = 0.38201 > 0.234` (-63.25%), `mask = 0.23381 > 0.150` (-55.87%).
    - Per-regime: failed `target` and `mask` across all 6 regimes; worst on `focal_loss` (`skin = 0.42413`, `target = 0.61849`, `mask = 0.37355`, `trend = 0.22756`) and `combined_stress` (`skin = 0.40385`, `target = 0.46539`, `mask = 0.25923`).
  - **Root cause**: Sharp localized nodal/tumor regression, yielding thermoplastic shell contact, tilted eccentric ring artifacts, and missing-sector extrapolation drove upper-tail surface errors (`Tail(|D|)`), bilateral 3D PTV clearance/protrusion errors, and 8-sector maximum mask-gap errors. The solver's own local diagnostics (`codex.txt`) showed 2.4–4.3 mm localized errors on focal changes under missing sectors.
- **Fairness & Oracle/Nop Verification**:
  - Every physical forward bound and metric formula in `tests/hidden_gen.py` and `tests/hidden_metrics.py` matches `environment/CONTRACT.md` verbatim.
  - Native Harbor Oracle (`bme-280-medicalphysi-quantificat__aJskGsW`): **`1.0`** (`50/50`, `109.23 s`, `200.52 MiB` peak RSS, 23.84%–48.78% pooled headroom, 16.61%–45.06% worst-regime headroom, `exception_info = null`).
  - Native Harbor Nop (`bme-280-medicalphysi-quantificat__fBuTi5T`): **`0.0`** (`0/1`, `exception_info = null`).

---

## 2. Absolute Final Gate — 2025–2026 Paper + Official Repo + Day-1 Anonymity

| Gate Item | Status | Verification Evidence |
|---|---|---|
| `paper.txt` (`>= 14,000` chars) | **PASS** | Exists (symlink to prefetched full text), **77,777 bytes**. |
| `paper.pdf` | **PASS** | Exists, valid PDF 1.7 document. |
| `upstream-repo/` | **PASS** | Exists, git HEAD `0a713611d45b26b6a870a9d952e42c3a951edaa7` (`kildealab/hngeonatomyx`, GPLv3), with substantive upstream helpers and slope functions embedded on the critical path. |
| `PROVENANCE.md` | **PASS** | Documents exact 2026 venue (*Journal of Applied Clinical Medical Physics*, 2026, 27(1), e70465; DOI `10.1002/acm2.70465`; 2025 arXiv preprint `2507.13630v1`) and Paper Sections/Equations ↔ Upstream Repo Files mapping. |
| Zero Provenance Leaks in `tasks/.../` | **PASS** | Recursive grep across `tasks/bme-280-medicalphysi-quantification-of-hea/` returned **0** paper title, author, venue, DOI, arXiv, or repo URL matches (only standard unmodified FSF GPLv3 links inside `environment/LICENSE.txt`). |
| Zero Anonymity Leaks in `tasks/.../` | **PASS** | Recursive grep returned **0** matches for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, or domestic mirror URLs. |

---

## 3. Final Adjudication Verdict

`bme-280-medicalphysi-quantification-of-hea` is **finalized** as **`sol62-medium-unsolved-0of1`** (`score = 96`, `real_systems_verified = true`, `anonymity_clean = true`, `gpu_required = false`).
