# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 2)

- **Task ID**: `bme-138-ieeetnsre-eeg2gait-a-hierarchical`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 CPUs, 4096 MB container / 3072 MiB RSS budget)
- **Audit Decision**: **`ready_for_luna`**
- **Score**: **`97 / 100`**
- **Real Defects**: **`0`**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (Iron Law #1)

| Requirement | Status | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json` confirms `pub_year: 2025` (IEEE TNSRE vol. 34, DOI `10.1109/tnsre.2025.3647101`, arXiv `2504.03757v2` dated 12 Feb 2026). |
| Full-text `paper.txt` & valid `paper.pdf` | PASS | `paper.txt` exists (`81,054` bytes `>= 14,000` chars); `paper.pdf` exists (`1,643,193` bytes, valid `%PDF-1.7` header). |
| `PROVENANCE.md` section-to-code mapping | PASS | Maps paper sections III.A–J, IV.A–D, V.D, VI.C–G directly to pinned upstream modules (`models/GaitGraph_model.py`, `models/DCN_model.py`, `utils/FreDF.py`, `sbj_dep_train.py`, etc.). |
| Pinned `upstream-repo/` & critical-path integration | PASS | `git rev-parse HEAD` matches `seed_spec.json` exact SHA `f07fce0550c4f69e18fd0138fac91e6a89a00372`. Direct source integration verified: `Conv2dWithConstraint` (`models/DCN_model.py`), `_GraphConv` (`LayerNorm`, `ReLU`/`ELU`), `_HierarchicalGCN` (depth-1 `GE1`, depth-2 `GE2` with `residual=True`), `adjs` + `get_adj(self_loop=True)` symmetric self-loop normalization (`models/GaitGraph_model.py`), and `FreDFLossWithEncouraging` (`alpha=0.5, beta=0.1, epsilon=1e-5`, `utils/FreDF.py`). Role B's `c2_standalone_bypass` fails `0.0` (`submission_integrity`). |

---

## 2. Day-1 Anonymity, Hygiene & `task.toml` Audit

- **Automated Regex & Filesystem Scan** across all files under `tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/`:
  - **0** leaks of paper title, authors, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, or upstream identifiers (`EEG2GAIT`, `GaitGraph`, `FreDF`, `TNSRE`, `nghanwei`, `FuXi`). (Four case-insensitive matches on `mobi` were strictly the ordinary English word `"mobile"`.)
  - **0** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), symlinks, or bytecode.
- **`task.toml`**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]`.
- **Docker Hygiene**: No leftover `bmebench-b-bme-138-*` verification images.

---

## 3. Real-BME-Systems Authenticity Audit

- **Authentic Biomedical Engineering Physics & Signal Pipeline**: Genuine real-time closed-loop mobile EEG-to-gait neural decoding grounded in the vendored hierarchical sensor graph and spectral-temporal loss:
  - Coupled 3-DOF rigid-scalp cap translation and yaw twist (`dx_c = d_x - theta * y_c`, `dy_c = d_y + theta * x_c`) with discrete coupled slip-and-twist jumps;
  - Adjacent-electrode (`< 30 mm`) sum-conserving resistive sweat/gel bridging, biphasic AC-coupled electrode-skin polarization pops & 3–5 channel ribbon-tug bursts, multi-level & drifting high-impedance degradation, `±65.0 µV` front-end amplifier rail saturation, scalp-sector dropouts, and 48-channel acquisition-bank dropouts;
  - Fixed strictly causal non-minimum-phase 10-tap `firstLayer` FIR + `LayerNorm`/`ELU`/residual hierarchical `SensorGraph` between Stage 1 (`SensorGraph.restore`) and Stage 2 (`Trajectory.decode`);
  - 3rd-order discrete-time biomechanical safety bounds (hip/knee/ankle ROM including strict knee non-hyperextension `[0.0°, 76.0°]`, velocity `<= 620 °/s`, acceleration `<= 9800 °/s²`, jerk `<= 240000 °/s³`).
- **Container & Runtime Execution**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, preserves default root user, sets single-threaded BLAS/OMP flags, runs 100% offline deterministically, and stays well inside the `<= 3 GiB` RAM budget (`507.58 + 498.14 = 1005.72 MiB` peak across Stage 1 + Stage 2).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Anti-Shortcut & No Recipe Leakage**: Neither a self-fuzzable exact-output puzzle nor a self-certifiable KKT problem. `environment/CONTRACT.md` specifies the physical forward equations, fixed graph specification, units, safety bounds, and SLA ceilings without leaking closed-form solver recipes.
- **100% Fairness & Oracle Headroom**:
  - Every check, ceiling (`POOLED_CEILINGS`, `TIER_CEILINGS`), safety limit (`SAFETY_BOUNDS`), causality tolerance (`1e-9`), and metric formula in `tests/run_verifier.py` matches `environment/CONTRACT.md` verbatim.
  - Minimum oracle headroom across all **78** continuous SLA checks is **`18.59%`** (`pooled__displacement`: `0.3541 <= 0.4350`), exceeding the `>= 15%` fairness requirement with zero flaky host-load microbenchmarks (`67.37 s` vs `600 s` timeout).
- **Competent Baseline & Round-1 Winner Defeat** (verified in `b-controls/r2/control_matrix.json` and `B-REPORT.md`):
  - All **8** adversarial controls score **`0.0`**, including `c1_nop` (`32/110`), `c2_standalone_bypass` (`1/2`), `c3_noncausal_lookahead` (`20/110`), `c4_decoupled_static` (`17/110`), **`c5_r1_winner`** (archived Round 1 `gpt-6.2-sol medium` winner, fails `31/110` across 5 families including biomechanical safety and all 6 pooled axes), **`c6_strong_2dof_clean_s2`** (causal safety-clean 2-DOF EKF + Huber IRLS + oracle Stage 2, fails `99/110` across 3 hidden families / 6 regimes), **`c7_strong_3dof_no_fault_kfs`** (causal safety-clean 3-DOF EKF + Huber IRLS + oracle Stage 2 without coupled fault KFs/slip GLRT, fails `104/110` across 2 hidden families / 3 regimes), and **`c8_oracle_s1_myopic_s2`** (`43/110`).
- **Oracle Integrity**: `solution/solve.sh`, `solution/restore.py`, and `solution/decode.py` never touch `/tests/`, only populate `# BEGIN EDIT .. # END EDIT`, mutate no read-only inputs or graph parameters, and pass all 12/12 perturbation + truncation causality probes with `0.000e+00` error.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

| Receipt | Trial ID | `reward.txt` | `exception_info` | Verifier Checks | Runtime | Peak Stage Memory |
|---|---|---:|---|---|---:|---:|
| **Oracle** | `bme-138-ieeetnsre-eeg2gait-a-hie__RWokHBC` | **`1.0`** | `null` | `110 / 110` (all 7 families) | `67.37 s` | `1005.72 MiB` |
| **Nop** | `bme-138-ieeetnsre-eeg2gait-a-hie__tuUeHNj` | **`0.0`** | `null` | `32 / 110` (`78` failed) | `4.31 s` | `983.14 MiB` |

Oracle safety worst-case across all 48 bouts: `z_max=1.350 (<=1.6)`, `d_max=4.500 (<=5.0)`, `hip=[-14.51, 36.71] ([-22, 48])`, `knee=[2.71, 70.58] ([0, 76])`, `ankle=[-15.33, 12.10] ([-24, 22])`, `vel_max=436.35 (<=620)`, `acc_max=8200.0 (<=9800)`, `jerk_max=198000.0 (<=240000)`.

---

## 6. Independent Ground-Truth & Physics Spot-Checks

Executed directly inside `bmebench-base-neuro-signal:arm64` against `tests/hidden_sim.py`, `tests/ref_graph.py`, `tests/ref_trajectory.py`, and `environment/CONTRACT.md`:

1. **Exact `ref_*` vs `environment/*` Parity**: `tests/ref_graph.py == environment/graph.py` (`True`), `tests/ref_trajectory.py == environment/trajectory.py` (`True`).
2. **Non-Minimum-Phase Causal FIR Verification**: Polynomial roots `max|root| in [1.179, 2.030]` (strictly outside unit circle), peak lags `{1, 2}`, nonzero lag-0 tap `min = 0.0738`, full `0–6 Hz` passband gain `min = 0.754 >= 0.75` — exact match with `CONTRACT.md` & `PROVENANCE.md`.
3. **48-Bout Simulator Guarantee Audit**: Across all 12 regimes × 4 bouts: electrode radius `[84.4, 95.2] mm`, nearest-neighbor spacing `[18.8, 25.9] mm`, `lead` RMS `[0.75, 1.30] µV` with CAR residual `2.33e-16`, `sigma in [0.45, 0.90] µV`, **0** startup (`i < 25`) bank dropouts or abrupt slips, **0** ground-truth safety bound violations, and `14,258` active `±65.0 µV` clipped samples in heavy clipping regimes.
4. **Waveform Loss Formula Parity**: Direct computation of `CONTRACT.md`'s `L(P, Q) - L(Q, Q)` equation matches `ref_trajectory.Trajectory` with `diff = 0.00e+00`.
