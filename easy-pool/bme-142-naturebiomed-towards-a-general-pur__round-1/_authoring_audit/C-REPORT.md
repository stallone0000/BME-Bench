# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-142-naturebiomed-towards-a-general-pur`

- **Task ID**: `bme-142-naturebiomed-towards-a-general-pur` (`T07_NRE`, `neuro-signal`, Round 1)
- **Verdict**: **`ready_for_luna`**
- **Score**: **`97 / 100`**
- **Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)
- **`seed_spec.json`**: Confirmed `pub_year = 2026`, `venue = "Nature Biomedical Engineering"`, `doi = "10.1038/s41551-026-01666-y"`, `repo_url = "https://github.com/cuhk-aim-group/neurostorm"`, `head_sha = "4d844bdf7c7b9203b2f467c1dbe56bb2ffca1725"`.
- **Full-text artifacts on disk**:
  - `authoring/bme-142-naturebiomed-towards-a-general-pur/paper.pdf` (dereferenced): valid PDF 1.7, 11 pages, `3,231,676` bytes.
  - `authoring/bme-142-naturebiomed-towards-a-general-pur/paper.txt` (dereferenced): `72,980` characters (`73,735` bytes, well above the `14,000`-character floor).
- **`PROVENANCE.md` crosswalk**: Explicitly maps paper Introduction, Fig. 1a–b, §4, §5 (Shifted Window Mamba Backbone, Spatiotemporal Redundancy Dropout Eqs. 1–3, fMRI Preprocessing) to upstream source files/lines (`models/neurostorm.py`: 44–83, 108–140, 168–196, 350–358, 360–409, 415–462, 1535–1549; `datasets/compute_roi_fc.py`: 76–104, 119–123) and clearly delineates Round 1 benchmark-specific multi-echo EPI extensions.
- **Upstream repo & critical-path integration**:
  - `authoring/bme-142-naturebiomed-towards-a-general-pur/upstream-repo/` verified at exact commit `4d844bdf7c7b9203b2f467c1dbe56bb2ffca1725`.
  - Direct spot-check of `upstream-repo/models/neurostorm.py` (`window_partition`, `_build_strd_masks`, `patchify`/`unpatch`) and `datasets/compute_roi_fc.py` (`extract_roi_from_volume`, `compute_correlation`) confirms faithful extraction into `environment/windows.py`, `environment/volume.py`, and `tests/verify.py`.
  - Critical execution path is enforced via SHA-256 locks on `windows.py`, `run.py`, and the fixed prefix of `volume.py` (all 4 SHA-256 digests independently re-verified), AST anti-override checks, runtime call-count probes (`WindowBlock.restore == 3/clip`, `Volume.unpatch == 4/clip`, `Volume.forward_decoder == 1/clip`), and Role B's `r1_ctrl2_standalone_bypass == 0.0`.

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Case-insensitive recursive scan across `tasks/bme-142-naturebiomed-towards-a-general-pur/` returned **0 matches** for paper title, author names, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, upstream method/repo names (`neurostorm`, `mamba`, `swin`, `strd`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups/paths (`labdata`, `/data/shared`), or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `environment/LICENSE` is clean generic Apache 2.0 with template placeholder `Copyright [yyyy] [name of copyright owner]`.
- `task.toml` has `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]` block.

## 3. Real-BME-Systems Authenticity & Infrastructure Gate (PASS)
- **Authentic BME computation**: Genuine online fixed-lag (`L = 2`) 4D multi-echo EPI fMRI inverse reconstruction grounded in upstream 4D shifted-window patchify/unpatch and redundancy survival (`WindowBlock.survival`) plus ROI functional connectivity evaluation. Models unknown 3D rigid head motion with jerks, biased/drifting/glitched optical motion-navigator telemetry, motion-coupled dynamic B0 susceptibility warping across alternating blip-up/blip-down phase-encode polarities, EPI spin-density Jacobian intensity conservation (`100 ln(1 + pe_scale * d_j w)`, `J > 0`), backward-causal slice timing (`(t - timing[z]) * tr`), TE-dependent BOLD (`B`) vs echo-independent (`N`) subspace separation, scanner-fixed echo-specific coil drift, isolated voxel spikes, and full-echo-frame readout transients.
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, retains default `root` user, enforces single-thread deterministic CPU execution (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), and runs 100% offline.
  - Peak RSS verified at `739.02 MiB` (`<= 3072 MiB` / `3 GiB` limit).
  - No stray `bme-142` verification Docker images remain (`docker images` checked).

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit (PASS)
- **Non-triviality & anti-shortcut**: Coupled nonconvex spatiotemporal registration + dynamic off-resonance B0 + Jacobian intensity conservation + multi-echo subspace separation + 3-way outlier/glitch/transient rejection under strict fixed-lag `L = 2` causality across 12 acquisition regimes and 6 competing axes. `CONTRACT.md` specifies the physical generative model, conventions, causality rule, invariants, and exact scoring formulas without leaking closed-form solver recipes.
- **Solution integrity**: Full inspection of `solution/solve.sh` and `solution/inverse.py` (678 lines) confirms zero cheating, zero `/tests/` access, zero external data or file I/O, and strictly causal `0..s` frame indexing using only `numpy` and `scipy.linalg`.
- **Fairness & headroom**: Every tested requirement, tolerance, and metric ceiling is explicitly specified in `instruction.md` and `environment/CONTRACT.md`, with zero flaky host-load microbenchmarks (`119.33 s` runtime vs `600.0 s` verifier timeout = `5.03×` margin). Oracle headroom exceeds the `>= 15%` fairness bar on every metric:
  - **Pooled headroom**: BOLD `+27.7%` (`0.09036 / 0.125`), Amplitude `+24.2%` (`0.10771 / 0.142`), Temporal `+27.1%` (`0.08889 / 0.122`), Connectivity `+51.0%` (`0.02892 / 0.059`), Echo `+21.6%` (`0.10187 / 0.130`), Peak-frame `+27.9%` (`0.16730 / 0.232`).
  - **Worst-regime headroom**: BOLD `+30.7%` (`R10`), Amplitude `+27.5%` (`R12`), Temporal `+31.8%` (`R05`), Connectivity `+49.8%` (`R07`), Echo `+26.3%` (`R12`), Peak-frame `+28.1%` (`R04`).
- **Role B wrong-control discrimination (verified on disk in `b-controls/r1/`)**: All `7/7` controls scored `0.0`, including `r1_ctrl1_nop` (`4/5`), `r1_ctrl2_standalone_bypass` (`4/5`), the archived Round 0 winning non-causal strategy `r1_ctrl3_r0_winning_noncausal` (`16/40`, failing causality + all 12 regimes + pooled SLAs), `r1_ctrl4_causal_rawnav_no_b0` (`22/40`), and 3 strong competent Round 1 causal baselines (`r1_ctrl5_strong_causal_no_eta`, `r1_ctrl6_strong_0lag_full_physics`, `r1_ctrl7_strong_L2_cauchy_no_group`, each `22/40`, failing all 12 regimes across 4 regime families and all 6 pooled SLAs).

## 5. Native Harbor 0.28.0 Receipts & Hidden-Assertion Spot-Checks (PASS)
- **Harbor `oracle` receipt** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-oracle/bme-142-naturebiomed-towards-a-g__vqdQEU7`):
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `n_errors = 0`.
  - `verifier/results.json`: **`40 / 40` passed** across all 9 hidden families (`integrity_and_antibypass` 9/9, `strict_fixed_lag_causality` 6/6 with `max_abs_diff = 0.000e+00`, `boundary_and_edge_geometry` 4/4, `physics_invariants_and_resources` 3/3 with `max_span_err = 4.419e-14` and `peak_rss = 739.02 MiB`, 4 regime families 12/12 across 336 clips, `pooled_suite_slas` 6/6).
  - Finished at `10:42:20 +0800`, strictly after the last modification to `tests/verify.py` (`10:36:56 +0800`) and all other task files.
- **Harbor `nop` receipt** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-nop/bme-142-naturebiomed-towards-a-g__wQUft4G`):
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `n_errors = 0`.
  - `verifier/results.json`: `4 / 5` passed, cleanly rejecting untouched starter `volume.py` (`volume_py_modified = false`).
- **Direct ground-truth spot-checks (`tests/verify.py` vs `environment/CONTRACT.md`)**:
  1. **Warped backward-causal slice sampling & EPI Jacobian conservation**: `apply_Se_field` / `apply_Se_static` implement `(1 - timing[z]) * X[t] + timing[z] * X[max(t-1, 0)]`, face-clamped trilinear sampling at `(i + delta_x, j + delta_y + pe_scale * w, z + delta_z)`, `dj_w = np.gradient(w_field, axis=1)`, `J = 1 + pe_scale * dj_w > 0.35`, and `100 * ln(J)` — exact 1:1 match with `CONTRACT.md`.
  2. **Strict `L = 2` causality & prefix truncation**: `check_strict_causality` perturbs all 5 time-indexed inputs jointly and by group strictly after `t_c + 2`, and tests prefix truncation to `T_tr = t_c + 3` for both mult-4 and non-mult-4 shifted lengths while asserting bit-exact token round-trip (`max_abs_diff <= 1e-10`) — exact match with `CONTRACT.md`.
  3. **Spatial map-span invariant & 6 evaluation metrics**: `span_residual` computes `max(abs(V - U @ lstsq(U, V, rcond=None)[0])) <= 1e-7`; `score_clip` computes `bold`/`amp` on `H = ~mask_voxel.any(axis=0)`, `temp` velocity RMS, 10-ROI nearest-center `float32` means + `np.corrcoef` + nonfinite-to-zero `conn`, true-operator `F_pred - F_true` `echo`, and worst-frame spatial RMS `peak`, with unrounded `<=` comparisons against exact contract ceilings — exact match with `CONTRACT.md`.
