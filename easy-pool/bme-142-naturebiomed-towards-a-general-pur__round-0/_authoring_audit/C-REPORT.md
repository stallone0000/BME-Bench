# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-142-naturebiomed-towards-a-general-pur`

- **Task ID**: `bme-142-naturebiomed-towards-a-general-pur`
- **Theme / Stack**: `T07_NRE` / `neuro-signal`
- **Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100** (0 real defects)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication Year | `seed_spec.json`: `pub_year = 2026` (*Nature Biomedical Engineering*, DOI `10.1038/s41551-026-01666-y`, arXiv `2506.11167v2`, 24 Mar 2026) | PASS |
| Full-Text Paper on Disk | `paper.pdf` (valid PDF v1.7, 3.1 MiB, 11 pages) & `paper.txt` (73,735 chars >= 14,000, 1,905 lines) | PASS |
| Official Upstream Repo | `upstream-repo/` exists; `git rev-parse HEAD` = `4d844bdf7c7b9203b2f467c1dbe56bb2ffca1725` (exact match to `seed_spec.json`) | PASS |
| `PROVENANCE.md` Crosswalk | Maps paper §5 Shifted Window Mamba Backbone, §5 Spatiotemporal Redundancy Dropout (Eqs. 1–3), Fig. 1b / §4–5 MAE patchify/reconstruction, and §5 ROI FC directly to `models/neurostorm.py` (`44–83, 108–140, 168–196, 350–358, 360–409, 415–462, 1535–1549`) and `datasets/compute_roi_fc.py` (`76–104, 119–123`) | PASS |
| Critical-Path Integration | `environment/windows.py` directly adapts `window_partition`, `window_reverse`, `_build_local_masks`, and `WindowBlock` (`forward_part1`, `restore`, `survival`) from `models/neurostorm.py`. `environment/volume.py` adapts `patchify`/`unpatch` and routes execution through `WindowBlock.restore` and `Volume.unpatch`. `tests/verify.py` enforces exact SHA-256 hashes, AST non-override, runtime call-count instrumentation (`restore=18, unpatch=24, decoder=6`), and uses pristine `WindowBlock.survival` for redundancy-weighted masking. `ctrl2_standalone_bypass` verified at `reward = 0.0`. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- Scanned the entire task tree (`tasks/bme-142-naturebiomed-towards-a-general-pur/**`, covering `instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) via case-insensitive regex for:
  - Paper title, author names, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, and upstream method identifiers (`neurostorm`, `cuhk`, `aim-group`, `2506.11167`, `s41551`, `strd`, `swin`, `mamba`, `peft`, etc.).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Result**: **0 matches (100% clean)**.
- `environment/LICENSE` is the generic Apache 2.0 text with placeholder boilerplate (`Copyright [yyyy] [name of copyright owner]`) and zero author/org attribution.
- `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and has no `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authorized Base Image & Offline Execution**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps the default `root` user, sets deterministic single-thread BLAS/OMP env vars, and runs 100% offline on CPU.
- **Authentic BME Computation**: Implements a physically grounded coupled multi-echo 4D fMRI inverse problem executing through the upstream 4D shifted-window patchify/unpatch and redundancy-survival pipeline. Agents must jointly recover BOLD ($T_2^*$-scaled by $TE_e/30$) and echo-independent log-amplitude ($N$) fields under framewise 3D motion ($\delta[t]$ with face-clamped trilinear sampling), interleaved per-slice acquisition timing ($t + \text{timing}[z]$), calibrated spatial mode spans (`maps`, `split`), temporal design + squared-exponential GP priors (`design`, `amp`, `tau`), echo-specific scanner-fixed coil drift (`coil`, `drift`), redundancy-driven patch censoring (including complete frame and spatial-hole gaps), unflagged isolated voxel spikes, and full-echo-frame transient readout failures (attenuation, bias, spatial ghosts, elevated noise).
- **Resource & Determinism Budget**: Peak RSS `1050.09 MiB` (`< 3072 MiB` / 3 GiB), total verifier wall time `31.01 s` (`19.4×` margin vs `600 s` timeout), reversed-order clip-independence diff `0.000e+00`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)

- **Non-Trivial / Anti-Shortcut**: Not a self-fuzzable puzzle or self-certifiable convex KKT problem; full-echo-frame transient failures plus isolated spikes make the inverse problem genuinely non-convex and couple voxel-level robustness with readout-group reliability. `CONTRACT.md` specifies the complete physical generative model and evaluation rules without leaking solver recipes or IRLS weighting schemes.
- **Role B Wrong-Control Discrimination (`authoring/.../b-controls/controls_summary.json`)**:
  - `ctrl1_nop`: `0.0` (rejected by `volume_py_modified`).
  - `ctrl2_standalone_bypass`: `0.0` (rejected by `volume_ast_no_override`).
  - `ctrl3_decoupled_static_nodrift`: `0.0` (fails 4 families: all 12 regimes + 5/5 pooled; pooled BOLD `1.604`, Echo `1.839`).
  - `ctrl4_gaussian_map_no_robust` (exact `S` + exact GP/design prior + exact drift, L2 MAP): `0.0` (fails 4 families: all 12 regimes + 5/5 pooled; pooled BOLD `0.399`, Temp `0.333`).
  - `ctrl5_strong_competent_cauchy_irls` (exact `S` + exact GP/design prior + exact echo-specific drift + 12-iter voxelwise Cauchy IRLS `c=2.385`, without echo-frame group failure modeling): `0.0` (passes 29/33 checks; fails `pooled_bold` `0.1575 > 0.152`, `pooled_temp` `0.1303 > 0.127`, `R09_echo_frame_attenuation`, and `R12_coupled_extreme`).
- **Oracle Integrity**: `solution/solve.sh` only replaces `forward_decoder` in `volume.py` (preserving the exact 1,688-byte fixed prefix) and copies `solution/inverse.py`, which uses pure `numpy`/`scipy` on `(y, packet)` without reading `/tests/` or mutating inputs.
- **Oracle Headroom**: Pooled headroom is `+21.4%` to `+31.0%`; worst-regime headroom is `+23.2%` to `+34.6%` (all well above the `>= 15%` fairness requirement). Zero host-load microbenchmarks ("There is no speed score").

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)

- **Harbor `oracle`** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-oracle/bme-142-naturebiomed-towards-a-g__oFX5kxS`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `33 / 33` passed across all 7 families (`integrity_and_antibypass` 9/9, `boundary_and_edge_geometry` 4/4, `physics_invariants_and_resources` 3/3, `motion_timing_and_drift_regimes` 4/4, `masking_geometry_and_echo_regimes` 4/4, `adversarial_corruption_and_extreme_regimes` 4/4, `pooled_suite_slas` 5/5); `elapsed_sec: 31.007`, `peak_rss_mib: 1050.09`, `max_span_err: 8.26e-14`.
  - Pooled: `bold=0.1194/0.152`, `amp=0.1311/0.190`, `temp=0.0992/0.127`, `conn=0.0512/0.074`, `echo=0.1226/0.177`.
  - Worst-regime: `bold=0.1343/0.178`, `amp=0.1498/0.229`, `temp=0.1104/0.146`, `conn=0.0668/0.087`, `echo=0.1399/0.206`.
- **Harbor `nop`** (`synth/b-verify-jobs/bme-142-naturebiomed-towards-a-general-pur-nop/bme-142-naturebiomed-towards-a-g__xtfND42`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `4 / 5` passed; cleanly rejected by `volume_py_modified`.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/verify.py` vs `environment/CONTRACT.md`)

1. **Coupled Sampling Operator `S` (`trilinear_sample_maps` & `apply_sampling_S`)**: Verified exact agreement with `CONTRACT.md` — scanner voxel `v=(i,j,z)` maps to `v + delta[t]` clamped to `[0, D-1] x [0, H-1] x [0, W-1]`, separable trilinear interpolation with full weight on integer centers, identical `delta[t]` for both `t` and `min(t+1, T-1)`, time weights `1 - timing[z]` and `timing[z]` summing to `1` on frame `T-1`.
2. **Spatial Map-Span Projection Invariant (`check_map_span`)**: Verified exact agreement with `CONTRACT.md` — row-major voxel flattening for `maps[:M]` (`B`) and `maps[M:]` (`N`), `np.linalg.lstsq(U, V, rcond=None)`, max absolute residual `<= 1e-7`.
3. **All Five Metrics, Atlas & Ceilings (`score_clip`, `make_atlas`, `CEIL_POOLED`, `CEIL_REGIME`)**: Verified exact agreement with `CONTRACT.md` — `H` defined as intersection of non-finite entries across all 3 echoes at identical integer indices (guaranteed nonempty), RMS over `H` for BOLD & Amplitude, temporal finite-difference RMS divided by `tr` over `t=0..T-2`, 10 nonempty nearest-center regions (farthest-point distinct centers, ties to first center) averaged to `float32` and correlated via `np.corrcoef` with nonfinite mapped to `0.0` over 45 upper-triangular pairs, clean `C` RMS over all echoes/voxels/frames, arithmetic mean of clip RMS per regime then mean over 12 regimes, exact unrounded inclusive ceiling values.
4. **Fixed File SHA-256 & Prefix Constants**: Independently recomputed SHA-256 hashes of `environment/windows.py`, `environment/run.py`, `environment/volume.py`, and the 1,688-byte prefix through `    def forward_decoder(self, y, packet):` — all four match `tests/verify.py` verbatim.

---

## 7. Final Decision

All mandatory audit gates pass with **0 defects** and **score = 96 / 100**. Approved as **`ready_for_luna`**.
