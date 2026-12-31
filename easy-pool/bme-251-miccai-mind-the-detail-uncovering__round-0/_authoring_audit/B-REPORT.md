# Role B Independent Verifier Report — `bme-251-miccai-mind-the-detail-uncovering`

## 1. Blind Pre-Check & Real-BME-Systems Audit
All agent-visible files (`instruction.md`, `task.toml`, `environment/*`, `PUBLIC-HANDOFF.md`) were audited strictly before reading `solution/`:
- **Day-1 Anonymity & Provenance**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/*`, and `tests/*`.
- **Base Image & User**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets thread limits (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and copies only `*.py` and `CONTRACT.md`.
- **Authenticity**: Genuine multi-coil SENSE follow-up knee MRI reconstruction and bounded counterfactual alternative search engine (`physics.MulticoilMRI`, conjugate-gradient data consistency, k-space measurement replacement, norm-ball projection, and region-feature diversity gradients in `engine.reconstruct`).
- **Contract Clarity**: All tensor shapes, dtypes, coordinate conventions, FFT normalization/centering, hook signatures, double-precision evaluation formulas, per-regime and pooled inclusive bounds, and hard per-image bounds (`‖Z - P‖ <= 2.55`, `‖AZ - y‖ <= 0.24`) are unambiguous and self-consistent.

---

## 2. Independent Hidden Verifier Architecture (`tests/`) & Role C Repair Fixes
Files in `tasks/bme-251-miccai-mind-the-detail-uncovering/tests/` (no `tests/Dockerfile`; Harbor 0.28.0 main-container verifier architecture):
- `test.sh`: Executable entrypoint ensuring `/logs/verifier` exists, cleaning up temporary directories via `trap cleanup EXIT`, pinning `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=1`, and guaranteeing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written cleanly even under candidate crashes or timeouts.
- `suite_gen.py`: Deterministic, offline generator of 12 distinct acquisition/tissue regimes × 12 follow-up slices (144 slices total, `H=96, W=128`, `C in {3, 4}`, `4.9–8.0x` acceleration, uneven / asymmetric / nearly periodic Cartesian masks with central ACS lines, varying coil sensitivities with `sum |S|^2 = 1`, coronal/sagittal/axial recurring knee anatomies, smooth low-frequency multiplicative complex drift with `‖T - P‖ <= 1.65`, circular complex Gaussian k-space noise RMS in `0.0010–0.0034`, and 6 nonoverlapping `15×15` boxes with 4 active and 2 inactive soft elliptical/curved/asymmetric-shoulder changes in phase with `P`), plus 4 adversarial boundary cases and the exact double-precision scorer.
- `worker.py`: Isolated candidate worker running in a freshly copied clean directory with byte-verified `engine.py` and `physics.py` and `/workspace/method.py`. Receives **only** public inputs (zero ground truth `T, D, active_idx` in worker memory), enforces `torch.set_num_threads(1)`, verifies zero monkey-patching of `engine` or `physics` callables, and records wall time, `ru_maxrss`, and `/proc/self/smaps_rollup` PSS/Shared_Clean (used only as non-cgroup fallback).
- `grade.py`: Master blind grader orchestrating 8 mandatory verification families (30 total recorded checks covering 144 main slices + 6 determinism probes + 4 boundary cases).

### Role C Repair Fixes Verified
1. **Defect B1 Fixed (`F3_boundary_and_adversarial_edge`)**: Removed the undocumented raw-tensor `box_order_equivariance` (`unordered_pair_diff <= 0.05`) check from `tests/grade.py`. All 4 boundary cases (`EDGE_border_boxes`, `EDGE_steep_phase`, `EDGE_thin_offset`, `EDGE_box_permutation`) are verified strictly against `CONTRACT.md` hard per-image bounds (`max_disp <= 2.55`, `max_res <= 0.24`), and all 5 contract losses are logged for diagnostics. Confirmed via `fair1_alt_box_signs` (an oracle variant assigning alternating `(+1, -1, +1, -1, +1, -1)` signs in `boxes` order) passing **`1.0` (`30 / 30`)**.
2. **Defect B2 Fixed (`F4_resource_and_hard_bounds/memory_budget_3gib`)**: Replaced triple-counted `ru_maxrss` summing with `CgroupMemoryMonitor` in `tests/grade.py`, measuring actual container peak memory via `/sys/fs/cgroup/memory.peak` (cgroup v2) with `/sys/fs/cgroup/memory/memory.max_usage_in_bytes` (cgroup v1) fallback, a 50 ms verification-window `/sys/fs/cgroup/memory.current` sampler guard against pre-verification agent-phase peaks above 3 GiB in read-only cgroup mounts, and a non-triple-counting `smaps_rollup` fallback outside containers. Baseline `nop` memory dropped from `2094.6 MiB` to **`1374.5 MiB`** (`cgroup_v2_peak`), and `oracle` dropped from `2095.1 MiB` to **`1473.0 MiB`** (`52.0%` headroom below `3072 MiB`). Confirmed via `fair2_500mb_worker` (an oracle variant allocating `500 MiB` of live working memory per worker) passing **`1.0` (`30 / 30`)** at **`2449.3 MiB <= 3072.0 MiB`**.

### 8 Mandatory Hidden Families
| Family | Checks | Scope / Criteria |
|---|---:|---|
| `F1_integrity_and_anti_bypass` | 4 | `method.py` presence, SHA-256 verification of `/workspace/engine.py` & `/workspace/physics.py`, clean-dir isolated `engine.reconstruct` execution, zero monkey-patching |
| `F2_determinism_and_isolation` | 2 | Reversed-order batch invariance (`<= 1e-4`) and isolated single-slice equivalence (`<= 1e-4`) across fresh subprocesses |
| `F3_boundary_and_adversarial_edge` | 4 | Border-touching boxes (`[0,0,15,15]`, `[113,81,128,96]`), steep wrapped prior phase, thin offset focal lesion (`sigma~0.55`, `±3 px`), and permuted box order — all verified against `CONTRACT.md` hard bounds |
| `F4_resource_and_hard_bounds` | 3 | Actual cgroup peak memory `<= 3072 MiB` (`cgroup_v2_peak`), all 288 images satisfy `‖Z - P‖ <= 2.55` and `‖AZ - y‖ <= 0.24` (double precision, no extra tolerance) |
| `F5_tight_regimes_2_4_6_12` | 4 | Regimes 2, 4, 6, 12 (`C=4`, `4.9–5.3x`, uneven/periodic/asymmetric): `(.086, .172, .264, .022, .138)` |
| `F6_moderate_regimes_1_3_7_8_9_10_11` | 7 | Regimes 1, 3, 7, 8, 9, 10, 11 (`C in {3,4}`, `5.6–6.4x`, strong drift/coil-phase/thin/curved): `(.116, .264, .409, .026, .214)` |
| `F7_extreme_stress_regime_5` | 1 | Regime 5 (`C=3`, `7.1–8.0x`, uneven/asymmetric, highest noise `0.0026–0.0034`, strong drift): `(.136, .305, .495, .0315, .295)` |
| `F8_pooled_12_regime_sla` | 5 | Equal-weighted average across all 12 regimes: `(.0975, .1925, .326, .022, .178)` |

---

## 3. Discrimination Controls & Fairness Regression Matrix
All 7 independent wrong controls in `b-controls/` plus 2 fairness regression solvers were evaluated freshly against `/tests/test.sh` inside the task container (`--cpus=2 -m 4096m`):

| Candidate | Description | Reward | Checks Passed | Peak Memory (`cgroup_v2_peak`) | Failed Families |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter `method.py` | `0.0` | `14 / 30` | `1375.7 MiB` | `F5, F6, F7, F8` |
| `ctrl2_bypass_monkeypatch` | Monkey-patches `engine._data_consistent` | `0.0` | `3 / 4` | — | `F1` |
| `ctrl3_naive_grad_ascent` | Decoupled `original` + engine `grad` ascent | `0.0` | `14 / 30` | `1364.9 MiB` | `F5, F6, F7, F8` |
| `ctrl4_strong_tikhonov_sense` | Classical full-image Tikhonov/Laplacian SENSE + sequential polynomial bg + top-4 box + `dc`-bracket | `0.0` | `15 / 30` | `1399.9 MiB` | `F5, F6, F7, F8` |
| `ctrl5_strong_no_dc_bracket` | Joint `(B, D)` + biharmonic + 4-of-6 + naive `±0.25 D` (no `dc` attenuation compensation) | `0.0` | `17 / 30` | `1411.6 MiB` | `F5, F6, F7, F8` |
| `ctrl6_strong_all6_laplacian_dc` | Joint polynomial `B` + complex Laplacian across all 6 boxes + `dc`-bracket | `0.0` | `15 / 30` | `1393.8 MiB` | `F5, F6, F7, F8` |
| `ctrl7_strong_inphase_4of6_laplacian_dc` | Joint deg-3 `B` + in-phase real `D` + 4-of-6 + 1st-order Laplacian + exact `4×4` `dc`-bracket | `0.0` | `28 / 30` | `1390.9 MiB` | `F7, F8` |
| `fair1_alt_box_signs` (regression test) | Valid alternating box-order sign assignment (`+1, -1, +1, -1, +1, -1`) | **`1.0`** | `30 / 30` | `1471.6 MiB` | None |
| `fair2_500mb_worker` (regression test) | Valid solver holding `500 MiB` working buffer per worker | **`1.0`** | `30 / 30` | `2449.3 MiB` | None |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Re-run cleanly after applying both Role C fixes:

| Agent | Harbor Reward | Exceptions | Checks Passed | Verifier Runtime | Timeout Margin (`600s`) | Peak Container Memory (`<= 3072 MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **`1.0`** | `0` | `30 / 30` | `40.88 s` (`65 s` total Harbor job) | `14.7×` | `1473.0 MiB` (`cgroup_v2_peak`) |
| `nop` | **`0.0`** | `0` | `14 / 30` | `23.27 s` (`45 s` total Harbor job) | — | `1374.5 MiB` (`cgroup_v2_peak`) |

### Oracle Pooled SLA Headroom Table
| Metric | Oracle Value | Contract Limit | Headroom |
|---|---:|---:|---:|
| `Detail` | `0.053622` | `0.0975` | **`45.0%`** |
| `Edge` | `0.129842` | `0.1925` | **`32.6%`** |
| `Spill` | `0.196778` | `0.3260` | **`39.6%`** |
| `Bracket` | `0.015160` | `0.0220` | **`31.1%`** |
| `Residual` | `0.091773` | `0.1780` | **`48.4%`** |
| Hard `max ‖Z - P‖` | `1.844440` | `2.5500` | **`27.7%`** |
| Hard `max ‖AZ - y‖` | `0.167153` | `0.2400` | **`30.4%`** |
| Peak Memory (`cgroup_v2_peak`) | `1473.0 MiB` | `3072.0 MiB` | **`52.0%`** |

All 12 individual regimes pass every bound cleanly (`13.1%–71.0%` per-regime metric headroom).

## 5. Verdict
`ready_for_c` — Both Role C defects (B1 and B2) are fixed and regression-tested, all 7 wrong controls still fail `0.0`, native Harbor 0.28.0 achieves `oracle = 1.0` and `nop = 0.0` with zero exceptions, and zero anonymity leaks exist.
