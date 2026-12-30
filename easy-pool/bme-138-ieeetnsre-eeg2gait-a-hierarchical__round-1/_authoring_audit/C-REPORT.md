# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-138-ieeetnsre-eeg2gait-a-hierarchical` (Round 1)

**Verdict**: **`ready_for_luna`**  
**Audit Score**: **96 / 100**  
**Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding
- **Metadata (`seed_spec.json`)**: `pub_year = 2025` (`in (2025, 2026)`), venue `IEEE TNSRE`, DOI `10.1109/tnsre.2025.3647101`, stack `neuro-signal`, theme `T07_NRE`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/paper.txt`: present on disk, **81,054 bytes** (`>= 14,000` chars).
  - `authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/paper.pdf`: present on disk, valid `PDF document, version 1.7, 7 page(s)`.
- **Pinned Upstream Repository**:
  - `authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/upstream-repo/` exists and `git rev-parse HEAD` equals the exact seed `head_sha`: `f07fce0550c4f69e18fd0138fac91e6a89a00372` (`origin: https://github.com/nghanwei/eeg2gait`).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section-by-section and equation-by-equation table mapping Paper Sections III.A–J, IV.A–D, V.D, and VI.C–G directly to upstream files (`models/GaitGraph_model.py`, `models/DCN_model.py`, `utils/FreDF.py`, `sbj_dep_train.py`, `utils/ft_dataset_build_ss.py`, `utils/utils.py`).
- **Substantive Source-Code Integration on Critical Path**:
  - `environment/graph.py` integrates upstream `Conv2dWithConstraint`, `_make_activation`, `_GraphConv`, `_HierarchicalGCN`, symmetric self-loop `get_adj`, 10-tap strictly causal `firstLayer`, dual `GE1`/`GE2` GCN pyramid branches with residual averaging, and grouped `spatialLayer` readout.
  - `environment/trajectory.py` integrates upstream `FreDFLossWithEncouraging` (`encouraging_loss`, MSE + full unnormalized FFT L1 waveform loss).
  - Verified critical-path usage: Role B's `c2_standalone_linear_bypass` fails (`reward = 0.0`, `45/108` cases, failing all 8 hidden families including `F1_integrity_and_antibypass` Stage-2 nonlinear graph inversion).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- **Agent-Visible & Task Directory Scan (`tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/`)**:
  - Zero occurrences of paper title, author names, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, or upstream identifiers (`EEG2GAIT`, `GaitGraph`, `FreDF`, `TNSRE`, `IEEE`, `MoBI`).
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - No task-root `README.md`, symlinks, or `__pycache__` artifacts in `tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/`.
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Packaging
- **Authentic Neuroengineering Execution**: Genuine mobile-EEG-to-gait causal neural decoding pipeline combining moving-cap lead-field + spatial gradient forward physics, nuisance subspace projection, coherent 2-DOF abrupt cap-slip detection vs. sparse electrode-skin RC polarization pop disambiguation, intermittent high-impedance contact gain/noise tracking, scalp-sector & acquisition-bank wireless dropouts, exact nonlinear causal hierarchical PyTorch GCN (`SensorGraph`) inversion, phase-resolved bilateral joint-angle decoding, discrete-time multi-step braking biomechanical safety barrier, and time-frequency encouraging waveform fidelity scoring (`Trajectory`). Not an offline JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Dockerfile & Runtime Compliance**:
  - Uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OMP (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`) and `PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline and deterministically on CPU; peak combined worker RSS is `991.8 MiB` (`<= 3072 MiB`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit
- **Anti-Shortcut & Anti-Leak**: Non-trivial coupled nonlinear dynamic filtering + ReLU GCN inversion + causal discrete-time viability control; `CONTRACT.md` specifies exact physical forward equations, fault distributions, causality rules, scoring formulas, ceilings, and hard bounds without leaking closed-form solver recipes.
- **Solution Integrity (`solution/solve.sh`, `restore.py`, `decode.py`)**: Cleanly injects only the `# BEGIN EDIT` / `# END EDIT` bodies into `/workspace/graph.py` and `/workspace/trajectory.py`; zero reads of `/tests/`, zero tampering, zero state leaks.
- **Fairness & Oracle Headroom**:
  - `environment/graph.py == tests/ref_graph.py` and `environment/trajectory.py == tests/ref_trajectory.py` byte-for-byte.
  - All 6 continuous metrics have `>= 20.1%` fair oracle headroom (`20.6%–36.8%` pooled; `20.1%–38.1%` worst-regime), well above the `>= 15%` requirement.
  - Ground-truth trajectories across all 48 graded bouts independently verified inside `bmebench-base-neuro-signal:arm64`: **0 safety violations** (`max|z|=1.32 <= 1.6`, `max|d|=4.45 <= 5.0 mm`, `max|v|=589.8 <= 720 °/s`, `max|acc|=9790.4 <= 12500 °/s²`, hip `[-10.22°, 39.37°]`, knee `[1.32°, 64.30°]`, ankle `[-11.86°, 15.44°]`).
  - Zero flaky host-load timing checks (`35.82 s` oracle verification vs. `600.0 s` verifier timeout = `16.7×` margin).
- **Wrong-Control & Round-0 Regression Discrimination (`b-controls/r1/control_matrix.json`)**:
  - `c1_nop`: `0.0` (`29/108`, fails 6/8 families)
  - `c2_standalone_linear_bypass`: `0.0` (`45/108`, fails 8/8 families)
  - `c2b_tamper_fixed_code`: `0.0` (`1/2`, fails `F1` fixed-code integrity immediately)
  - `c3_decoupled_static`: `0.0` (`15/108`, fails 7/8 families)
  - `c4_strong_competent_baseline` (causal Huber-IRLS + alternating `(z,b,d)` + EWMA + exact causal Stage 2): `0.0` (`22/108`, fails 7/8 families)
  - `c5_strong_ekf_baseline` (causal 8-D manifold EKF + Huber weighting + exact causal Stage 2): `0.0` (`62/108`, fails 6/8 families)
  - `c6_r0_noncausal_banded` (Round 0 winning non-causal bidirectional smoothing archetype from `HARBOR-SOL62M-R0.json`): `0.0` (`16/108`, fails 7/8 families including `F2_strict_causality`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
Timestamps confirm both Harbor runs completed (`08:19:46` and `08:20:11`) after the latest edit to `tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/` (`08:14:35`).

- **Oracle (`synth/b-verify-jobs/bme-138-ieeetnsre-eeg2gait-a-hierarchical-oracle/bme-138-ieeetnsre-eeg2gait-a-hie__3shSsyy/`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `108 / 108` cases passed across all 8 families (`F1`–`F8`), `elapsed_sec: 35.82`, `safety_violations_count: 0`, `peak_rss_mib.total: 991.84`.
- **Nop (`synth/b-verify-jobs/bme-138-ieeetnsre-eeg2gait-a-hierarchical-nop/`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `29 / 108` passed (`79` failed across 6/8 families).

---

## 6. Spot-Check of Hidden Assertions vs. `CONTRACT.md`
1. **Strict Zero-Lookahead Causality & Boundary Lengths (`F2_strict_causality`)**: Verifies both same-length future perturbation and prefix truncation (`tol = 1e-9`) on Stage 1 and Stage 2 across 4 adversarial regimes/cuts (`R02@37`, `R06@260`, `R07@540`, `R12@810`), plus boundary lengths `N ∈ {1, 5, 15, 64}` with valid non-startup NaN placements (`bank dropout` only at `i=40..50 >= 25`). Matches `CONTRACT.md` verbatim; oracle achieves `0.00e+00` error on every causality probe.
2. **Stage-2 Independent Nonlinear Graph Inversion (`F1_integrity_and_antibypass`)**: Feeds clean `ref_graph.SensorGraph(xyz, lead).encode(Z_true @ lead.T)` from a novel calibration (`N = 400`) to Stage 2 in an isolated worker and checks `ang_mae <= 0.15°` and `vel_rms <= 8.0 °/s`. Directly enforces genuine nonlinear `SensorGraph` inversion; strictly easier than the noisy contract ceilings (`0.301°` / `12.15 °/s`), and oracle achieves `0.0185°` / `0.559 °/s` (`> 87%` headroom).
3. **Scoring Formulas, Ceilings & Hard Safety Bounds (`F3`–`F8`)**: Every pooled ceiling (`0.256, 0.102, 0.301, 12.15, 4.67, 0.685`), per-regime ceiling (`0.362, 0.115, 0.343, 13.80, 5.11, 0.945`), safety bound (`|z|<=1.6, |d|<=5.0, hip [-28,54], knee [-6,82], ankle [-30,24], |v|<=720, |acc|<=12500`), worst-1.0s sliding RMS window (`k in [0, N-100]`), and `float32` `L(a, Y) - L(Y, Y)` waveform loss in `tests/run_verifier.py` matches `CONTRACT.md` exactly.

---

## Final Decision
All hard-reject gates, authenticity checks, anonymity checks, fairness & headroom checks, Round-0 regression & competent-baseline discrimination checks, and native Harbor 0.28.0 receipts pass with zero defects. Approved as **`ready_for_luna`**.
