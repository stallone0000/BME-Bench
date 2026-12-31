# Role C Final Gate Adjudication Report — `bme-292-npjdigitalme-hierarchical-multi-ta`

**Verdict**: **FINALIZED (`sol62-medium-unsolved-0of1`)**  
**Score**: **95 / 100** | **Round**: `0` | **Subdomain**: `T08_BSWS` | **Stack**: `neuro-signal` | **GPU Required**: `false`  
**Verified UTC**: `2026-12-31T10:34:33Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate (`gpt-6.2-sol medium`, x1)

- **Trial**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-292-npjdigitalme-hie-r0-a1-1798712384/bme-292-npjdigitalme-hierarchica__ADRgd86`
- **Task Checksum**: `5cd93cd1c1ec800e1cfb23f1d26fd656a4555effc50e355c6cf42a0f8daebce5` (identical across oracle, nop, and solver trials)
- **Execution Validity**: **100% VALID** (`exception_info: null`, `reward_valid: true`, `rate_limited: false`, 36 turns, 32 command executions, 5,469 reasoning output tokens, 795.4 s total wall time, 295.38 s verifier time, 1,249.0 MiB peak RSS).
- **Reward**: `0.0` (`15 / 28` checks passed; `13 / 28` failed).

### Failure Analysis (Genuine Biomedical Signal & SO(3) Estimation Complexity)

The solver cleanly passed every non-accuracy gate:
- `integrity_and_interface`: **6/6 PASS** (frozen SHA-256 pins, isolated worker, upstream `FoldStandardizer` and `HierarchyConsistencyLoss` interfaces preserved).
- `physical_and_probability_invariants`: **2/2 PASS** (all 288/288 restored walks finite, bounded `<= 200`, `| ||G|| - 9.81 | <= 1e-4`; all 288/288 reconciled triples valid on simplex, exact tree marginals `<= 1e-7`, `HierarchyConsistencyLoss(1.0) <= 1e-7`).
- `determinism_and_isolation`: **1/1 PASS** (`max_restore_diff = 0.00e+00`, `max_reconcile_diff = 0.00e+00`).
- `memory_budget_3gib` (`1249.0 <= 3072 MiB`) and `runtime_budget_550s` (`295.38 <= 550 s`): **PASS**.
- Pooled `L` (`0.105224 <= 0.191`, `+44.91%`), `W` (`0.045908 <= 0.062`, `+25.95%`), `D` (`0.038205 <= 0.076`, `+49.73%`), and `C02_slow_strap_drift`: **PASS**.

The solver failed purely on coupled rigid-body gravity recovery (`G`) and downstream 10-head network fidelity (`H`):
- **Pooled `G`**: `0.077986 > 0.056` (`-39.26%`), failing 11/12 conditions (`C01`, `C03`–`C12`; worst on `C01_static_mount_noise = 0.09428` and `C04_differential_bias = 0.08792`).
- **Pooled `H`**: `0.037974 > 0.0338` (`-12.35%`), failing 7/12 conditions (`C01`, `C04`, `C06`, `C08`, `C10`, `C11`, `C12`).
- **Root Cause**: Inspection of `agent/codex.txt` confirms the solver wrote a genuine multi-iteration pipeline (`gait_recovery.py` + TV-median `losses.py`) and built its own local synthetic test bench (`/tmp/check_gait.py`), even noting gravity as its dominant error. However, its decoupled estimator (frame-dependent phase features followed by shortest-arc tilt `_rotation_between` and separate horizontal yaw smoothing over heuristic slip splits) could not resolve the coupled `(phase, R_m(t) in SO(3), scale)` ambiguity across `(G, L, W)` under large mount rotations, slips, differential biases, and packet loss. In contrast, the contract-compliant oracle uses rotation-invariant norm-based cyclic DP plus coupled per-site banded Gauss-Newton IRLS directly on `SO(3)` (exact tangent Jacobian `-cross_matrix(pred)`), achieving `28/28` PASS (`pooled G = 0.03015`, `+46.16%` headroom; `pooled H = 0.02803`, `+17.07%` headroom). Zero task bugs, ambiguities, or hidden traps exist.

---

## 2. Preflight Oracle & Nop Receipts (Native Harbor 0.28.0)

| Trial | Reward | Cases | Runtime | Peak RSS | Exceptions |
|---|---:|---:|---:|---:|---:|
| `bme-pf-bme-292-npjdigitalme-hierarchi-ora-r0` (`oracle`) | **1.0** | 28 / 28 | 64.29 s | 1150.9 MiB | 0 |
| `bme-pf-bme-292-npjdigitalme-hierarchi-nop-r0` (`nop`) | **0.0** | 8 / 24 | — | — | 0 |

---

## 3. Absolute Final Gate: 2025–2026 Paper, Upstream Repo & Day-1 Anonymity

- **`paper.txt`**: Present (`70,253` chars `>= 14,000`).
- **`paper.pdf`**: Present (`5,102,479` bytes, 30-page PDF).
- **`upstream-repo/`**: Present, verified `git rev-parse HEAD` = `74549fcceda37e98bbce939848ec6cba6b67d1cd`.
- **`PROVENANCE.md`**: Present with exact 2026 `npj Digital Medicine` DOI (`10.1038/s41746-026-02988-6`) and full Paper Sections/Equations ↔ Upstream Repo Files mapping.
- **Anonymity & Provenance Leak Scan (`tasks/bme-292-npjdigitalme-hierarchical-multi-ta/`)**: **CLEAN** — zero occurrences of paper title, author names, venue, DOI, repository/paper URLs, hostnames, usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`), `labdata`, `/data/shared`, or domestic mirror URLs across all task files (standard Apache 2.0 URLs in `environment/LICENSE` and generic `H-MTL` notice in `environment/NOTICE` only).
