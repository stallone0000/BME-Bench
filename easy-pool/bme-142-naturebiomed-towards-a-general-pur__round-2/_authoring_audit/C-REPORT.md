# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2 Re-Audit) — `bme-142-naturebiomed-towards-a-general-pur`

- **Task ID**: `bme-142-naturebiomed-towards-a-general-pur` (Theme: `T07_NRE`, Stack: `neuro-signal`, Platform: `linux/arm64` CPU)
- **Round**: Round 2 (hardened zero-lookahead causal multi-echo EPI fMRI reconstruction with moving-tissue RF spin history and pre-log paired simultaneous-slice leakage)
- **Verdict**: **`ready_for_luna`** (Score: **`96 / 100`** — **0 defects**, all 3 prior Role B defects verified closed)

---

## 0. Closure Verification of Prior Role C Round 2 Defects
All three Role B defects raised in the prior Round 2 audit (`13:15`) were independently verified as **completely resolved**:
1. **Anonymity / `__pycache__` leak closed**: `tasks/bme-142-naturebiomed-towards-a-general-pur/environment/__pycache__/` has been deleted; `find tasks/bme-142-naturebiomed-towards-a-general-pur/ -name "__pycache__" -o -name "*.pyc"` returns empty; all 9 public files match `PUBLIC-HANDOFF.md` SHA-256 checksums verbatim; full-tree grep scan across `tasks/bme-142-naturebiomed-towards-a-general-pur/` returns **zero** leaks.
2. **Fresh native Harbor 0.28.0 `oracle` and `nop` receipts verified on cleaned tree**: Both `bme-142-naturebiomed-towards-a-g__oRA8Kjb` (`oracle = 1.0`, `70/70`, `143.476 s`) and `bme-142-naturebiomed-towards-a-g__tUTtEPs` (`nop = 0.0`, `5/7`, `0.001 s`) ran after cleanup (`13:17–13:21`) with identical clean `task_checksum = 7396cd4cd2c5fa41935ccc10736b7089c594648ea46c33c86a0e4bfacca88134` and `exception_info = null`.
3. **Round 2 `B-REPORT.md`, `B-STATUS.json`, and Docker hygiene closed**: Both files updated (`13:22`) with verified Round 2 metrics and all 6 Round 2 wrong controls (`ctrl1..ctrl6`); zero stray `bme-142` Docker images or containers remain.

---

## 1. Hard-Reject Iron Law — Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)
- **`seed_spec.json`**: Verified `pub_year = 2026` (`Nature Biomedical Engineering`, DOI `10.1038/s41551-026-01666-y`, arXiv `2506.11167`), official repository `https://github.com/cuhk-aim-group/neurostorm`, `head_sha = 4d844bdf7c7b9203b2f467c1dbe56bb2ffca1725`.
- **Full-text paper on disk**:
  - `authoring/bme-142-naturebiomed-towards-a-general-pur/paper.txt`: **73,735 bytes** (`>= 14,000` chars).
  - `authoring/bme-142-naturebiomed-towards-a-general-pur/paper.pdf`: valid **PDF 1.7, 11 pages**.
- **Official upstream repo on disk**:
  - `authoring/bme-142-naturebiomed-towards-a-general-pur/upstream-repo/` verified at exact commit `4d844bdf7c7b9203b2f467c1dbe56bb2ffca1725` with `models/neurostorm.py` (65,191 B), `models/patchembedding.py` (2,259 B), `datasets/compute_roi_fc.py` (12,852 B), `datasets/preprocessing_volume.py` (13,669 B), and Apache 2.0 `LICENSE` (11,357 B).
- **`PROVENANCE.md` crosswalk**: Concrete section/equation/line mapping from paper §5 (`window_partition`, `window_reverse`, `SwinTransformerBlock4D.forward_part1`, `_build_strd_masks`, `_apply_strd`, `patchify`/`unpatch`, `extract_roi_from_volume`/`compute_correlation`) to `environment/windows.py`, `environment/volume.py`, `environment/run.py`, and ROI functional connectivity scoring in `tests/sim.py`, with explicit documentation of Round 2 benchmark-specific extensions.
- **Critical-path integration**: `environment/windows.py` and `environment/run.py` are SHA-256 locked, `environment/volume.py` fixed prefix/signature and AST single-definition rules are enforced, runtime hooks verify exact call counts (`WindowBlock.restore == 3`, `Volume.unpatch == 4`, `Volume.forward_decoder == 1`), and `ctrl2_standalone_bypass` fails with `0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Complete public file checksum verification** (all 9 files match `PUBLIC-HANDOFF.md` verbatim):
  - `environment/CONTRACT.md`: `28abd7704bc52427addca29e94ea63d2074c92f2770ff122a390cc719b138944`
  - `environment/Dockerfile`: `c951d85e03616763d0924d79ad11c7ddde68e41daa0c2bb7c952a26fdae48830`
  - `environment/LICENSE`: `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` (clean Apache 2.0 text)
  - `environment/run.py`: `05dbc180673cc3cd86c8f32a44c638b33fc003579d19499659da0aaa51fab1fc`
  - `environment/smoke.py`: `3d68decd742c44794f69a0a36177946586ef23a4347a527405b79598b58dfa2a`
  - `environment/volume.py`: `09393ccc573bd23e077ec3252c47f835bac08ace4c6ebd6ff1c7394246f2ca85`
  - `environment/windows.py`: `474d86b533f3ae5d53586d8fa35d308e5a8c93073f64e1d18835249d9496428a`
  - `instruction.md`: `d059c107e758df32889c36412b6402ab81f20fe88802e95481d0b36c7e36703e`
  - `task.toml`: `d3d6a17b681096e4692eae5561dac5f7483e51d475a8ce3aa190a7a3234a274a`
- **Zero leaks across entire task tree**: Grep across `tasks/bme-142-naturebiomed-towards-a-general-pur/` confirmed **0** hits for paper title, authors, venue, DOI, arXiv/bioRxiv/GitHub/GitLab URLs, upstream project name (`neurostorm`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, domestic mirror URLs, or `bme-142` slug. Zero `__pycache__` or `*.pyc` files exist anywhere in `tasks/`.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 1200.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic biomedical engineering physics & inverse reconstruction**: Zero-lookahead causal 4D multi-echo EPI fMRI inverse solver executing through the upstream 4D shifted-window and patchify/unpatch pipeline and evaluated with 10-region ROI functional connectivity, coupling:
  - Unknown 3D head motion (`delta_true`) with biased/drifting/glitched navigator telemetry (`delta`, `nav_drift`, `nav_sd`);
  - Motion-coupled dynamic off-resonance `B0` susceptibility distortion (`b0_basis`, `b0_motion`, `b0_amp`, `b0_tau`, alternating `pe_scale`) with diffeomorphic spin-density Jacobian intensity modulation (`J > 0`);
  - Moving-tissue spoiled RF excitation and persistent longitudinal magnetization (`t1`, `flip`, `rf`, unknown transmit gain `b[U]`, `0 < m <= 1`, persisting unbroken across flip changes and missing frames);
  - Backward-causal slice acquisition timing (`timing`) and calibrated multi-echo BOLD (`B`) / echo-independent (`N`) GP+design subspace priors;
  - Pre-log intensity-conserving half-FOV paired simultaneous-slice (SMS) leakage (`mix`, unknown per-echo offsets `h[E]`, `Y_e + Y_e_p == D_e + D_e_p`);
  - Scanner-fixed receiver coil drift (`coil`, `drift`), isolated voxel spikes, full-echo readout transients, and redundancy-driven patch loss under strict zero-lookahead (`L = 0`) streaming.
- **Container & offline determinism**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, sets `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline on CPU, and stays well within the `3072 MiB` RAM ceiling (oracle peak RSS **`696.29 MiB`**).

---

## 4. Anti-Shortcut, Fairness, Wrong Controls & Ground-Truth Spot-Check (PASS)
- **No shortcuts / no recipe leakage**: Non-convex, nonlinear coupled causal state-space + calibration inverse problem; `CONTRACT.md` specifies only the physical forward model, interface, zero-lookahead rule, invariants, and acceptance ceilings without leaking solver algorithms.
- **`solution/solve.sh` & `solution/inverse.py` clean**: Installs an independent zero-lookahead causal filter (`inverse.py`, using Numba-compiled forward/Jacobian physics kernels and whitened posterior updates) into `Volume.forward_decoder`; never reads `/tests/` or external data.
- **Ground-truth spot-checks (`tests/verify.py` & `tests/sim.py` vs `CONTRACT.md`)**:
  1. **Integrity & fixed-region locks (`verify.py:30-35, 114-149`)**: Independently verified `EXPECTED_VOLUME_PREFIX_LEN = 1647`, `sha256(volume.py[:1647]) == 12eb32ccbf9cb374bc2ad7512510d71d2d403571f0fb942ee86bd94d3a166a54`, exact signature `    def forward_decoder(self, y, packet):`, and exact SHA-256 matches for `windows.py` and `run.py`.
  2. **Zero-lookahead causality probes (`verify.py:313-394`)**: Verified all 11 checks — future `y` + mask perturbations (`t_cut = 0, 6, 12, 26` with an explicit 2-frame gap at `t = 11, 12`), joint perturbation of all 7 time-indexed telemetry/protocol keys (`delta`, `nav_drift`, `design`, `drift`, `flip`, `rf`, `mix` at `t_cut = 0, 11, 19`), window-shift repacking (`repack_shift`), and prefix truncation (`T_trunc = 8, 13, 21`, including non-multiples of 4) with altered shifts — all enforcing `max_abs_diff <= 1e-10` per `CONTRACT.md`.
  3. **Forward physics, invariants & metrics (`sim.py`)**: Verified exact equation-for-equation alignment with `CONTRACT.md` for `b0_motion` + `np.gradient(w, axis=1)` + `J_det > 0` assertion, spoiled RF excitation `g_t = 1 + 0.12 * tanh(b_rf @ rf[:, t])` + `m_state` recursion (`0 < m <= 1`), backward-causal `S_e`, pre-log half-FOV paired SMS leakage `l_leak = 0.35 / (1 + exp(-mix - 0.55 * h))` with `Y_e + Y_e_p == D_e + D_e_p` conservation assertion, and all 6 metrics (`bold`, `amp`, `temp`, `conn` 10-region float32 `np.corrcoef`, `echo` via true warped `S_e`, `peak`) + `1e-7` map-span residual + exact pooled and per-regime ceilings.
- **Wrong-control discrimination (`b-controls/r2/ctrl1..ctrl6`, independently cross-checked against each control's `logs/results.json`)**: All **6 / 6** scored **`0.0`**:
  - `ctrl1_nop`: `0.0` (`5/7`, rejected on unmodified `volume.py`)
  - `ctrl2_standalone_bypass`: `0.0` (`4/7`, rejected on prefix/AST checks)
  - `ctrl3_decoupled_static`: `0.0` (`28/70`, failed all `6/6` regimes + `6/6` pooled; pooled BOLD `4.06857`)
  - `ctrl4_strong_competent_baseline`: `0.0` (`28/70`, failed all `6/6` regimes + `6/6` pooled; pooled BOLD `2.00955`)
  - `ctrl5_r1_winning_2frame_lag` (**archived Round 1 winning strategy**): `0.0` (`18/70`, failed `10/11` zero-lookahead causality + all `6/6` regimes + `6/6` pooled; pooled BOLD `4.93732`)
  - `ctrl6_strong_2step_image_reg` (**strongest competent baseline**, nonlinear Gauss-Newton registration + GP/design + B0/Jacobian + coil drift + slice timing + Cauchy IRLS): `0.0` (`28/70`, failed all `6/6` regimes + `6/6` pooled; pooled BOLD `0.84560`, Amp `1.08145`, Temp `0.40441`, Conn `0.28454`, Echo `1.27550`, Peak `1.51424`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)
- **Harbor `oracle`** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-oracle/bme-142-naturebiomed-towards-a-g__oRA8Kjb`):
  - `task_checksum`: `7396cd4cd2c5fa41935ccc10736b7089c594648ea46c33c86a0e4bfacca88134`
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `reward_valid = true`.
  - `verifier/results.json`: **70 / 70** passed across all 13 families (`elapsed_sec = 143.476 s`, `scored_runner_sec = 71.848 s`, **8.36×** timeout margin vs `1200 s`; `peak_rss_mib = 696.29 MiB`; determinism & causality max diff `0.000e+00`; max span residual `8.615e-14`).
  - **Oracle headroom (all `>= 15%`)**:
    - Pooled: BOLD `0.15140 <= 0.198` (`+23.53%`), Amp `0.16719 <= 0.238` (`+29.75%`), Temp `0.13525 <= 0.238` (`+43.17%`), Conn `0.03223 <= 0.052` (`+38.02%`), Echo `0.13143 <= 0.206` (`+36.20%`), Peak `0.22183 <= 0.357` (`+37.86%`).
    - Worst regime (`loss`): BOLD `0.20124 <= 0.240` (`+16.15%`), Amp `0.22451 <= 0.278` (`+19.24%`), Temp `0.15748 <= 0.249` (`+36.76%`), Conn `0.03996 <= 0.0556` (`+28.14%`), Echo `0.16312 <= 0.2225` (`+26.69%`), Peak `0.32597 <= 0.393` (`+17.06%`).
- **Harbor `nop`** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-nop/bme-142-naturebiomed-towards-a-g__tUTtEPs`):
  - `task_checksum`: `7396cd4cd2c5fa41935ccc10736b7089c594648ea46c33c86a0e4bfacca88134` (exact match to oracle)
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `reward_valid = true`, `5 / 7` checks (`volume_py_modified_from_starter` rejected in `0.001 s`, `peak_rss_mib = 493.36 MiB`).

---

## 6. Final Verdict
- **Status**: `ready_for_luna`
- **Score**: `96 / 100`
- **Defects**: `0`
