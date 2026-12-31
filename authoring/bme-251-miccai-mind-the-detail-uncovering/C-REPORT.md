# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-251-miccai-mind-the-detail-uncovering`

**Verdict**: **`ready_for_luna`** (Score: **96 / 100**)  
**Summary**: Re-audited after Role B's repair of Defects B1 and B2 in `tests/grade.py` and `tests/worker.py`. All hard-reject gates pass with **zero defects**: 2025 paper & official repo grounding is authentic and on the critical execution path, anonymity is 100% clean across all task files, both prior verifier fairness/accounting defects are cleanly resolved and regression-tested, all 7 wrong controls (including 4 strong classical/partial baselines) fail `0.0`, and fresh post-repair native Harbor 0.28.0 receipts confirm `oracle = 1.0` (`30 / 30`, `40.88 s`, `1473.0 MiB` `cgroup_v2_peak`) and `nop = 0.0` (`14 / 30`, `23.27 s`, `1374.5 MiB` `cgroup_v2_peak`).

---

## 1. Full-Text 2025–2026 Paper + Official Repo Verification — PASS (20 / 20)
- **`seed_spec.json`**: `pub_year = 2025`, `venue = MICCAI`, `subdomain = T02_BIIP_TECH`, `stack = imaging-gpu`, `repo_url = https://github.com/nikolasmorshuis/sdr`, `head_sha = fa01135ae6032375771bbb30f70a81cbc4599ddf`.
- **Full-text artifacts on disk**:
  - `paper.txt`: Exists (symlink to prefetched), **26,389 bytes** (`>= 14,000` chars).
  - `paper.pdf`: Exists (symlink to prefetched), valid PDF 1.5 (`arXiv:2507.00670v1`, 10 pages in `seed_spec.json`).
  - `PROVENANCE.md`: Maps Paper §§3.1–3.4, Eq 1–4, Alg 1, and §§4–6 / Figs 3–5 concretely to `sdr/physics.py`, `sdr/method.py`, `sdr/detector.py`, `sdr/boxes.py`, `sdr/data.py`, and `sdr/synthetic.py`.
- **Upstream repo & critical-path integration**:
  - `upstream-repo/` exists with verified `git rev-parse HEAD == fa01135ae6032375771bbb30f70a81cbc4599ddf`, containing `sdr/physics.py`, `sdr/method.py`, and `sdr/synthetic.py`.
  - `environment/physics.py` is directly adapted from `upstream-repo/sdr/physics.py` (`fft2c`, `ifft2c`, `MulticoilMRI`, `conjugate_gradient`, with Hermitian `_dot` fix).
  - `environment/engine.py` is directly adapted from `upstream-repo/sdr/method.py` (`_data_consistent`, `_project`, sequential variant updates with ROI magnitude features and autograd repulsion gradients calling `method.Search`).
  - `tests/grade.py` + `tests/worker.py` enforce exact SHA-256 verification of `engine.py` (`5b923f2c...`) and `physics.py` (`8d54cec5...`) and detect/reject monkey-patching (`ctrl2_bypass_monkeypatch = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS (15 / 15)
- Full case-insensitive scan across all 14 files in `tasks/bme-251-miccai-mind-the-detail-uncovering/` (`instruction.md`, `task.toml`, `environment/*`, `solution/*`, `tests/*`):
  - **0 leaks** of paper title, author names (`Morshuis`, `Schlarmann`, `Küstner`, `Baumgartner`, `Hein`), venue (`MICCAI`, `Springer`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, `ViTDet`, or `fastMRI`.
  - **0 leaks** of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `task.toml` has `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`.
- `environment/Dockerfile` copies only `*.py` and `CONTRACT.md`.

---

## 3. Real-BME-Systems Authenticity Gate — PASS (20 / 20)
- Authentic multi-coil SENSE follow-up knee MRI reconstruction and bounded counterfactual contrast-bracketing search: complex coil sensitivity encoding (`MulticoilMRI`), orthonormal centered 2D FFT, 5–8× Cartesian undersampling masks (uneven/asymmetric/nearly periodic with central ACS lines), Hermitian conjugate-gradient data consistency, k-space measurement replacement, smooth multiplicative complex field drift, phase-locked localized tissue changes, and autograd ROI-feature diversity updates in `engine.reconstruct`.
- `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically on CPU (`gpus = 0` in `task.toml`, explicitly specified in `instruction.md` and `CONTRACT.md`).
- `solution/solve.sh` + `solution/search.py` implement a clean physics-based solver (hybrid-space polynomial drift projection, per-row ridge unmixing, damped Gauss–Newton parametric profile fitting with residual re-seeding, and data-consistency-compensated contrast updates) with zero cheating and zero `/tests/` reads.

---

## 4. Role B Repair Verification, Fairness & Discrimination — PASS
Verified both prior Role C defects are cleanly fixed in `tests/grade.py` and `tests/worker.py`:
1. **Defect B1 Fixed (`F3_boundary_and_adversarial_edge`)**:
   - Removed the undocumented raw-tensor `box_order_equivariance` (`unordered_pair_diff <= 0.05`) gate.
   - All 4 boundary cases (`EDGE_border_boxes`, `EDGE_steep_phase`, `EDGE_thin_offset`, `EDGE_box_permutation`) are now checked strictly against `CONTRACT.md` hard per-image bounds (`max_disp <= 2.55`, `max_res <= 0.24`), with all 5 contract losses logged diagnostically.
   - Regression-verified by Role B with `fair1_alt_box_signs` (`1.0`, `30 / 30`).
2. **Defect B2 Fixed (`F4_resource_and_hard_bounds/memory_budget_3gib`)**:
   - Replaced triple-counted `ru_maxrss` summing with `CgroupMemoryMonitor` reading `/sys/fs/cgroup/memory.peak` (`cgroup_v2_peak`, with cgroup v1 fallback, 50 ms verification-window `memory.current` guard against pre-verification agent spikes in read-only cgroup mounts, and deduplicated `smaps_rollup` fallback outside containers).
   - Verified in Harbor receipts: `nop` dropped from `2094.6 MiB` to **`1374.5 MiB`** (`cgroup_v2_peak`) and `oracle` dropped from `2095.1 MiB` to **`1473.0 MiB`** (`52.0%` headroom below `3072 MiB`). Regression-verified with `fair2_500mb_worker` (`1.0`, `30 / 30`, `2449.3 MiB`).
3. **Anti-Shortcut & Baseline Discrimination**:
   - `CONTRACT.md` specifies exact interfaces, forward model, population ranges, and double-precision metric formulas without leaking closed-form solver recipes.
   - All 7 wrong controls in `b-controls/` (`ctrl1_nop`, `ctrl2_bypass_monkeypatch`, `ctrl3_naive_grad_ascent`, and 4 strong baselines `ctrl4`–`ctrl7`, including `ctrl7` passing `28/30` yet failing `F7` & `F8`) fail `0.0`.

---

## 5. Ground-Truth Spot-Check Against `CONTRACT.md` — PASS
Spot-checked hidden evaluation logic in `tests/suite_gen.py` and `tests/grade.py` against `CONTRACT.md`:
1. **`Edge` loss (`score_slice_double`, lines 555–563)**: Computes right (`R[:, :-1] & R[:, 1:]`) and down (`R[:-1, :] & R[1:, :]`) forward differences strictly on interior pixel pairs within `R` with no wrap/padding, normalized by `‖G(D)‖` in double precision — exact match.
2. **`Bracket` loss (`score_slice_double`, lines 569–578)**: Computes `q(Z) = Re(sum_B conj(D)*(Z-T)) / sum_B |D|^2` per active box, sorts `(q(U), q(V))` independently per box into `(low, high)`, averages `max(|low + 0.20|, |high - 0.20|)` over the 4 active boxes, and adds `0.10 * Detail` — exact match.
3. **Population, regime tiers & hard bounds (`REGIME_SPECS`, `LIMITS`, `make_case`)**: `12 × 12 = 144` slices (`H=96, W=128, C in {3,4}`, `K in [16..26]` -> `4.9–8.0×`, `‖T - P‖ <= 1.65` asserted, noise RMS `0.0010–0.0034`), exact match on all 4 threshold rows (`pool`, `tight={2,4,6,12}`, `mid={1,3,7,8,9,10,11}`, `hard={5}`) and unnormalized hard bounds (`2.55`, `0.24`).

---

## 6. Verified Native Harbor 0.28.0 Receipts (Post-Repair)
Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-251-miccai-mind-the-detail-uncovering-{oracle,nop}` (both completed `2026-12-31T06:56:54Z` and `06:57:48Z`, strictly after `tests/grade.py` and `tests/worker.py` were updated at `06:55:40Z`):

| Agent | Trial ID | `reward.txt` | `exception_info` | Checks | Verifier Time | Peak Memory |
|---|---|---:|---|---:|---:|---:|
| `oracle` | `bme-251-miccai-mind-the-detail-u__bsZtB6g` | **`1.0`** | `null` | `30 / 30` | `40.88 s` (`14.7×` margin) | `1473.0 MiB` (`cgroup_v2_peak`) |
| `nop` | `bme-251-miccai-mind-the-detail-u__cLy7HRR` | **`0.0`** | `null` | `14 / 30` (`F5–F8` fail) | `23.27 s` | `1374.5 MiB` (`cgroup_v2_peak`) |

- **Oracle pooled SLA headroom**: `Detail 45.0%` (`0.053622 / 0.0975`), `Edge 32.5%` (`0.129842 / 0.1925`), `Spill 39.6%` (`0.196778 / 0.3260`), `Bracket 31.1%` (`0.015160 / 0.0220`), `Residual 48.4%` (`0.091773 / 0.1780`).
- **Hard bounds headroom**: `max_disp 27.7%` (`1.844440 / 2.55`), `max_res 30.4%` (`0.167153 / 0.24`), `memory 52.0%` (`1473.0 / 3072.0 MiB`).
- **Minimum per-regime headroom**: `13.1%` on Regime 6 (`tight`, `bracket = 0.019118 / 0.022`), with all pooled metrics `>= 31.1%` headroom.

---

## 7. Score Breakdown (`96 / 100`)
- Paper & Official Repo Grounding: **20 / 20**
- Anonymity & Zero Provenance Leaks: **15 / 15**
- Real-BME-Systems Authenticity: **20 / 20**
- Anti-Shortcut & Baseline Discrimination: **15 / 15**
- Verifier Fairness, Resource Accounting & Harbor Receipts: **26 / 30** (clean, fair, accurate cgroup v2 accounting, 31–48% pooled headroom; minor `-4` note that minimum single-regime headroom is `13.1%` on Regime 6 `bracket`, while all pooled metrics exceed `31%` headroom and both regression tests pass cleanly)

**Final Decision**: **`ready_for_luna`** (0 defects).
