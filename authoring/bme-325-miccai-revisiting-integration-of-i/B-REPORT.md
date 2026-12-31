# Role B Blind Independent Verifier Report — `bme-325-miccai-revisiting-integration-of-i`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited **strictly prior to any evaluation of `solution/`** (and without reading `solution/` or Role A's internal reports/tests):

- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub links, hostnames, usernames, local paths, or mirror URLs appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**` (only the standard Apache-2.0 URL inside `environment/LICENSE`). All 12 file SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image and preserves the default `root` user required by Harbor Codex. `task.toml` configures `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: The workspace installs real upstream Apache-2.0 PyTorch multimodal fusion modules (`SparseMetadataEncoder` in `dictionary.py`, `SliceFeatureFusion` and `BiDirectionalCrossModalAttentionFusionV2` in `fusion.py`, `MultiTaskHead` in `heads.py`) wired into a calibrated frozen 4-phase liver MRI series readout (`scanner.py` + 11,121-parameter `calibration.txt`). Extending `model.header.evidence` and `model.joint.assemble` requires joint multimodal physical-Bayesian inference over multi-station permutations, 5×5 breath-hold spatial structure, respiratory artifacts, and contiguous DICOM header-copy provenance while preserving downstream calibrated series readout representations.
- **Contract Clarity**: `CONTRACT.md` specifies exact tensor shapes, dtypes, read-only rules, editing boundaries (`# Extension boundary`), exact zero-on-all-NaN and doubly-stochastic (`1e-5`) invariants, row-major float64 lexicographical tie-breaking, all five loss formulas, and exact per-regime (`0..11`) and pooled SLA limits with zero contradictions or ambiguities.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Designed completely blind from `CONTRACT.md` and `environment/` alone (three clean files, zero archives, zero internet dependency):

- **`tests/sim.py`**: Independent first-principles T1-weighted spoiled gradient echo (SPGR, `TR = 4 ms`, flip angles `10–16°`) liver MRI forward simulator anchored to the `CONTRACT.md` population log-signal landmarks, with:
  - Patient-level baseline relaxation (`R1`), contrast strength, delayed bolus wash-in, and linear vascular partial-volume mixing with liver parenchyma;
  - Common anatomic z-trends across stations (`S ∈ {9, 10, 11, 12}`), acquisition-specific gain, smooth z-drift, smooth 2D spatial bias drift, and 3D correlated fine spatial texture (`0.13–0.16` local log-fluctuations) persisting along adjacent slices of a breath hold with acquisition-specific residual misregistration;
  - Respiratory localized attenuation blobs and phase-encoding row streaks;
  - Complex (Rician) noise prior to magnitude formation, rounded and saturated to `[0, 65535]`;
  - Contiguous Markov header-copy provenance runs across stations (mean copy rate `~25.6%` overall, adjacent-phase plausible-copy bias), exam-wide channel-0 time offsets, channel scatter `(σ₀≈0.60, σ₁≈0.25 before rounding, σ₂≈0.70)`, and field-/block-/station-level NaN missingness;
  - Fresh random candidate permutations at every station.
- **`tests/grade.py`**: Isolated subprocess grader streaming all 24 independent scoring blocks (`12 regimes × 2 blocks × B=384 = 9,216 exams`) to `/workspace/worker.py 384` (ensuring ground-truth permutations and header-copy flags never enter the candidate's process memory). Enforces **15 test families / 19 mandatory checks**:
  1. `integrity_and_boundary` (5 checks): pristine SHA-256 of all 7 frozen files; exact byte-prefix SHA-256 up to `# Extension boundary` plus AST 4-space method verification for `SparseMetadataEncoder.evidence` and `BiDirectionalCrossModalAttentionFusionV2.assemble`; upstream execution through `scanner.load()` + `scanner.recover()` verifying `context` identity and read-only (`writeable=False`) input non-mutation; bit-identical determinism + boundary/edge cases (`S=9` all-NaN headers, `S=12` extreme out-of-range tags `[-2.5, 5.5]`, `0` and `65535` saturated pixels, identical-frame tie case); and exam-level independence (`B=1` vs `B=384` slices).
  2. `resource_budget` (1 check): peak combined RSS (`VmHWM` of worker + grader) `<= 3072 MiB` (3 GiB) on 2 CPU cores.
  3. `regime_00` .. `regime_11` (12 distinct adversarial clinical/physical regimes, 2 independent blocks each):
     - `regime_00` (`nominal_baseline`, `S=10`)
     - `regime_01` (`respiratory_streaks`, `S=11`): elevated row streaks & localized attenuation
     - `regime_02` (`delayed_washin`, `S=10`): delayed bolus arrival & low flip-angle T1 weighting
     - `regime_03` (`vascular_partial_volume`, `S=9`): elevated aorta/portal-vein mixing with liver parenchyma
     - `regime_04` (`weak_contrast_cirrhosis_mix`, `S=10`): weak contrast + delayed wash-in + partial volume + baseline relaxation shift (moderate routing tier `0.095 / 0.230`)
     - `regime_05` (`exam_time_offset_drift`, `S=12`): pronounced exam-wide channel-0 time offset
     - `regime_06` (`sparse_missing_headers`, `S=10`): heavy field-, block-, and whole-station missingness
     - `regime_07` (`contiguous_plausible_copies`, `S=11`): elevated contiguous runs (`p_copy=0.32`, `p_stay=0.88`, `85%` adjacent-phase plausible copies)
     - `regime_08` (`low_snr_rician`, `S=9`): strong complex Rician noise prior to magnitude formation
     - `regime_09` (`severe_copy_plus_respiratory`, `S=11`): combined high adjacent-phase copy runs + severe respiratory streaks & attenuation (wide tier `0.120 / 0.272 / 0.300 / 0.220 / 0.030`)
     - `regime_10` (`gain_drift_misreg`, `S=12`): elevated acquisition gain/spatial drift + inter-phase misregistration
     - `regime_11` (`compound_low_contrast_drift_copy`, `S=12`): compound weak contrast + delayed wash-in + Rician noise + time offset + contiguous adjacent copies (wide tier)
  4. `pooled_sla` (1 check): equal-weighted average across all 12 regimes vs exact pooled `CONTRACT.md` ceilings.
- **`tests/test.sh`**: Hardened entry point with `mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and crash-safe fallback ensuring `results.json` and `reward.txt` are always written.

---

## 3. Discrimination Controls Matrix (5 Independent Wrong Controls)

All wrong-control scripts are stored privately under `authoring/bme-325-miccai-revisiting-integration-of-i/b-controls/` (never inside `tasks/`) and were evaluated against the frozen verifier inside `bmebench-b-bme-325-miccai-revisiting-integration-of-i:verify` (`--cpus=2`):

| Control | Description | Reward | Checks Passed | Peak Mem | Failure Summary |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 2 / 19 | 787.6 MiB | Fails upstream execution, determinism/edge-cases, all 12 regimes, pooled SLA |
| `ctrl2_bypass` | Standalone bypass editing frozen `scanner.py` | **0.0** | 1 / 15 | — | Caught immediately by `frozen_files_sha256` (`modified scanner.py`) |
| `ctrl3_decoupled_naive` | Raw `frame_logits` + 30-iter Sinkhorn + static trust | **0.0** | 3 / 19 | 1467.1 MiB | Fails doubly-stochastic conservation (`row_err=1.45e-2 > 1e-5`) on edge & regime blocks |
| `ctrl5_frame_logits_exact` | Raw `frame_logits` + exact 24-perm normalization + per-frame tag agreement | **0.0** | 6 / 19 | 1652.8 MiB | Passes all safety/integrity/resource checks; fails **12/12 regimes** and **5/5 pooled axes** (`rout=0.2129`, `brk=0.4461`, `fret=0.5885`, `frej=0.2438`, `drft=0.0784`) |
| `ctrl4_strong_baseline` | **Strong competent baseline**: robust row-median + trimmed-col de-streaking, 2-iter exam-level EM with anatomic z-centering, exam-wide ch-0 time offset, exact rounded-Gaussian ch-1 CDF, exact 24-perm inference, iterative fusion (lacking breath-hold spatial chain & contiguous header HMM) | **0.0** | 7 / 19 | 1685.6 MiB | Passes all safety/integrity/resource checks and `regime_00`; **fails 11/12 regimes** (`regime_01..regime_11`) and **4/5 pooled axes** (`rout=0.0748 > 0.0468`, `brk=0.1688 > 0.107`, `fret=0.3178 > 0.244`, `drft=0.0237 > 0.0172`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

- **`oracle`**: `reward.txt = 1.0`, `19/19` checks passed, `0` Harbor exceptions, verifier runtime **`85.406 s`** (`7.03×` below `verifier.timeout_sec = 600.0`), peak memory **`1754.2 MiB`** (`worker 810.5 MiB + grader 943.7 MiB <= 3072 MiB`), exact `0.0` exam-independence discrepancy (`B=1` vs `B=384`).
- **`nop`**: `reward.txt = 0.0`, `2/19` checks passed, `0` Harbor exceptions, verifier runtime **`25.292 s`**.

### Pooled Oracle vs Strong-Baseline vs SLA Limit Table

| Metric | Oracle | Strong Baseline (`ctrl4`) | Pooled Limit | Oracle Headroom | Strong Baseline Margin |
|---|---:|---:|---:|---:|---:|
| Routing | 0.011192 | 0.074775 | 0.0468 | **+76.09%** | -59.77% (FAIL) |
| Broken exams | 0.017253 | 0.168837 | 0.1070 | **+83.88%** | -57.79% (FAIL) |
| False retention | 0.190040 | 0.317795 | 0.2440 | **+22.11%** | -30.24% (FAIL) |
| False rejection | 0.116207 | 0.136640 | 0.1640 | **+29.14%** | +16.68% (PASS) |
| Readout drift | 0.011239 | 0.023697 | 0.0172 | **+34.66%** | -37.77% (FAIL) |

### Per-Regime Oracle Performance & Headroom (All 12 Regimes, `B=384 × 2` blocks each)

| Regime | Name | S | Routing | Broken | False Ret | False Rej | Drift | Min Oracle Headroom | Strong Baseline |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `nominal_baseline` | 10 | 0.00064 | 0.00130 | 0.15554 | 0.09573 | 0.00627 | **+43.02%** (`fret`) | PASS |
| 1 | `respiratory_streaks` | 11 | 0.01732 | 0.03906 | 0.19019 | 0.10570 | 0.00901 | **+30.33%** (`fret`) | FAIL (3 axes) |
| 2 | `delayed_washin` | 10 | 0.00546 | 0.00521 | 0.17942 | 0.10122 | 0.00906 | **+34.28%** (`fret`) | FAIL (3 axes) |
| 3 | `vascular_partial_volume` | 9 | 0.00511 | 0.00651 | 0.16824 | 0.10005 | 0.00841 | **+38.37%** (`fret`) | FAIL (3 axes) |
| 4 | `weak_contrast_cirrhosis_mix` | 10 | 0.01086 | 0.01302 | 0.19338 | 0.10094 | 0.00992 | **+29.16%** (`fret`) | FAIL (2 axes) |
| 5 | `exam_time_offset_drift` | 12 | 0.00005 | 0.00000 | 0.17625 | 0.13493 | 0.01011 | **+35.44%** (`fret`) | FAIL (1 axis) |
| 6 | `sparse_missing_headers` | 10 | 0.00125 | 0.00130 | 0.18118 | 0.12159 | 0.01123 | **+33.63%** (`fret`) | FAIL (2 axes) |
| 7 | `contiguous_plausible_copies` | 11 | 0.01499 | 0.01693 | 0.20913 | 0.12550 | 0.01399 | **+23.40%** (`fret`) | FAIL (3 axes) |
| 8 | `low_snr_rician` | 9 | 0.00747 | 0.01432 | 0.17600 | 0.10201 | 0.00872 | **+35.53%** (`fret`) | FAIL (3 axes) |
| 9 | `severe_copy_plus_respiratory` | 11 | 0.03663 | 0.06250 | 0.23873 | 0.14908 | 0.01892 | **+20.42%** (`fret`) | FAIL (4 axes) |
| 10 | `gain_drift_misreg` | 12 | 0.00239 | 0.00260 | 0.16468 | 0.10441 | 0.00791 | **+39.68%** (`fret`) | FAIL (1 axis) |
| 11 | `compound_low_contrast_drift_copy` | 12 | 0.03214 | 0.04427 | 0.24774 | 0.15333 | 0.02131 | **+17.42%** (`fret`) | FAIL (4 axes) |

Every continuous SLA axis across all 12 regimes and pooled meets `>= 17.42%` fair oracle headroom (binding pooled headroom `+22.11%`, binding regime headroom `+17.42%` to `+23.40%` right in the `15%–24%` sweet spot).

## 5. Verdict

**`ready_for_c`** — Independent blind verification succeeded cleanly on first Harbor pass (`oracle = 1.0`, `nop = 0.0`, `0` exceptions, `5/5` wrong controls failed including a strong competent exam-EM + time-offset baseline, `7.03×` timeout margin, `1.71 GiB / 3.0 GiB` peak memory).
