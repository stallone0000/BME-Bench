# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-255-neurips-from-articulated-kinematic`

- **Task ID**: `bme-255-neurips-from-articulated-kinematic` (`T09_BRB`, stack: `physics-robotics`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict 2025–2026 Paper & Official Upstream Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication year | `seed_spec.json` reports `pub_year = 2026` (NeurIPS 2026, arXiv `2605.08712v3`). | **PASS** |
| Full-text paper on disk | `authoring/.../paper.txt` exists (`150,648` chars `>= 14,000` chars). `authoring/.../paper.pdf` exists and is a valid PDF v1.7 (`41` pages, `10,344,917` bytes, verified via `file -L` and `pdfinfo`). | **PASS** |
| Upstream repo & exact SHA | `authoring/.../upstream-repo/` exists with `origin = https://github.com/arlo0o/kvlr` and exact `git rev-parse HEAD == 3e6730dde8ef0e5a02736f47628e75f7cf5bef17` matching `seed_spec.json`. | **PASS** |
| Provenance mapping | `PROVENANCE.md` maps Paper §3.2 Eq 1, §4, §5, §6, C.1 Eqs 22–24, C.3 Eqs 25–29, D.2–D.6, and downstream sections to concrete upstream files (`KVLR/utils/action_utils.py` L338–577, `scripts/evaluate_video_metrics.py`, `KVLR/models/action_encoder.py`, `KVLR/models/kvlr_student.py`, etc.) and explicitly documents every adaptation choice. | **PASS** |
| Substantive source-code integration on critical path | Inspected `environment/action_utils.py` side-by-side against `upstream-repo/KVLR/utils/action_utils.py` L338–577: `_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, and `build_camera_intrinsic` are faithfully preserved on the scoring critical path (`fields()`), adapted to an in-memory SI articulated needle-driver phantom. Verifier enforces byte-for-byte SHA-256 prefix integrity (`9338` bytes, `46ff8d536948f7322373d5ba9e3c62fbda6c326e05d5daba87620dc161909f3e`) before executing untrusted code, and Role B proved `ctrl2_standalone_bypass == 0.0` (`16/83`) and `ctrl7_prefix_tamper == 0.0` (`0/83`). | **PASS** |

---

## 2. Day-1 Anonymity & Zero Provenance / Environment Leak Check (PASS)

- **Agent-visible files** (`instruction.md`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/action_utils.py`, `environment/smoke.py`, `environment/LICENSE`, `task.toml`):
  - Zero paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
  - Only standard Apache 2.0 template URLs (`http://www.apache.org/licenses/...`) appear in `environment/LICENSE`, with generic placeholder `Copyright [yyyy] [name of copyright owner]`.
- **Entire task directory (`tasks/bme-255-neurips-from-articulated-kinematic/`)**:
  - Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope.cn`).
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)

- **Authentic BME physics/robotics task**: 9-DOF articulated surgical needle-driver pose and joint-motion recovery (3D wrist position, SO(3) rotation vector, shaft bend angle, independent bilateral jaw openings) fusing noisy stereo laparoscope marker tracks with lagged, biased, drifting, jump-corrupted instrument proprioception, evaluated directly via the upstream kinematic action-field renderer (`fields()` producing 3 semantic classes + 6 continuous depth/rotation/velocity/acceleration planes). Not a stdin/stdout JSONL puzzle and not a generic `model.fit()` ML wrapper.
- **Container & resource budget**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and runs 100% offline deterministically.
  - Measured Harbor `oracle` peak RSS is `0.0762 GiB` (`<= 3.0 GiB` limit) and runtime is `53.51 s` (`<= 480 s` submission / `600 s` verifier limit, `11.2x` headroom).
- **Oracle cleanliness**: `solution/solve.sh` and `solution/tracker.py` implement a clean banded MAP / IRLS + leave-one-out encoder shock detector + stereo optical-flow synchronizer + distal jaw-swap disambiguator, with zero `/tests` references or shortcuts.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Non-triviality & anti-shortcut**:
  - Coupled non-convex, non-Gaussian inverse tracking problem (unknown integer clock lag `L in [-3, 3]`, shared-instant persistent encoder jumps, sustained bilateral jaw-tip label swaps, sustained single-camera marker displacements, complete optical outages, monocular/occluded views, and heavy burst outliers). Neither self-fuzzable nor self-certifiable convex KKT.
  - `environment/CONTRACT.md` clearly specifies geometry, bounds, observation/error structure, scoring definitions, and ceilings without leaking any closed-form algorithm recipe.
- **Discrimination verified in Role B's private control suite (`b-controls/results/`)**:
  - `ctrl1_nop`: `3/83` (`0.0`)
  - `ctrl2_standalone_bypass` (encoder-only): `16/83` (`0.0`)
  - `ctrl3_decoupled_naive` (lag + Huber constant bias + SavGol): `27/83` (`0.0`)
  - `ctrl4_strong_competent` (independently verified in `ctrl4_strong_competent.py`: full lag-aligned sparse coupled Gauss-Newton trajectory smoother with joint state + drift + read-noise + jerk priors and Huber optical M-estimation): `34/83` (`0.0`, passes `contract_integrity` 6/6, fails all 12 regimes & all 5 pooled SLAs)
  - `ctrl5_no_jaw_swap` (ablation removing jaw-swap handling): `80/83` (`0.0`)
  - `ctrl6_no_jump_model` (ablation removing encoder jump model): `28/83` (`0.0`)
  - `ctrl7_prefix_tamper`: `0/83` (`0.0`)
  - `blind_map_ref` (Role B independent blind solver): `83/83` (`1.0`, `82.89 s`)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Inspected Role B's native Harbor 0.28.0 artifacts directly (no redundant re-run needed):

- **Oracle (`bme-255-neurips-from-articulated-kinematic-oracle/bme-255-neurips-from-articulated__aGbWoKo`)**:
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `reward_valid: true`, `task_checksum: 5bd15772bc28d8433c1a1fef2a30807bdab5cf7490d8e5901b14c46e1167cd48`.
  - All files under `tasks/bme-255-neurips-from-articulated-kinematic/` predate the Harbor run (`<= 06:21:40Z` vs Harbor start `06:27:58Z`), confirming exact receipt freshness.
  - `verifier/results.json`: `83/83` passed (`0` failed) across all 14 families (`contract_integrity`, `R01`–`R12`, `pooled_sla`), `worker_sec = 53.342 s`, `total_verify_sec = 53.506 s`, `peak_rss_gib = 0.0762`.
  - **Fair oracle headroom (`>= 15%` across all continuous metrics)**:
    - Pooled: Part `+23.07%` (`0.01100 <= 0.01430`), Depth `+21.97%` (`0.08427 <= 0.10800` mm), Joint `+20.10%` (`0.00340 <= 0.00426` rad), Velocity `+52.39%` (`0.00214 <= 0.00449`), Acceleration `+60.08%` (`0.00104 <= 0.00261`).
    - Worst-regime: Part `+27.26%` (`R07`), Depth `+27.75%` (`R07`), Joint `+18.30%` (`R11`), Velocity `+59.67%` (`R11`), Acceleration `+65.59%` (`R11`).
- **Nop (`bme-255-neurips-from-articulated-kinematic-nop/bme-255-neurips-from-articulated__gan5aq5`)**:
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `reward_valid: true`, identical `task_checksum`.
  - `verifier/results.json`: `3/83` passed (`80` failed), `total_verify_sec = 0.438 s`.

---

## 6. Ground-Truth Hidden Verifier Spot-Check vs `CONTRACT.md` (PASS)

1. **Encoder clock lag indexing (`CONTRACT.md` vs `tests/suite_gen.py` L253–254)**:
   - Contract states `enc` row `j` measures optical index `j - 3 - L` for constant `L in [-3, 3]`.
   - `suite_gen.py` generates `q_full` on optical indices `[-6, T+5]` (so `q_full[k]` is optical index `k - 6`), slices `Q = q_full[6 : 6+T]`, and sets `start_idx = 3 - L`, `enc_true = q_full[start_idx : start_idx + T + 6]`. Row `j` is `q_full[3 - L + j]`, i.e., optical index `(3 - L + j) - 6 = j - 3 - L`. Exact match.
2. **Raster scoring & channel subsets (`CONTRACT.md` vs `tests/ref_ops.py` L253–316)**:
   - Paint order `0->1, 1->2, 2->3, 2->4` with last writer wins (`SEMANTIC_COLORS = {0:(255,0,0), 1:(0,255,0), 2:(0,0,255), 3:(0,0,255)}`), frames `range(1, T-1, 5)` (`t = 1, 6, ..., 71` for `T = 76`), float32 raster planes promoted to float64 before differences.
   - `S = sem_t > 0`, `A = sem_e > 0`, `F = any(S, -1)`, `J = S[..., 1] | S[..., 2]` (wrist + jaws), `Part = 1 - 2|S∩A|/(|S|+|A|)`, `Depth = 1000 * mean(|dt - de|_F)`, `Joint = mean(|rt - re|_J)`, `Velocity = mean(||vt - ve||_2 on F)`, `Acceleration = mean(|at - ae|_F)`, using `fields(X, f)` for semantic and `fields(X, f, Q)` for the 6 continuous planes. Exact match.
3. **Physical bounds & anti-bypass coupling (`CONTRACT.md` vs `tests/ref_ops.py` L229–250 & `tests/suite_gen.py` L350–391)**:
   - Inclusive bounds `X, Y in [-40, 40]`, `Z in [50, 125]`, `||r|| in [0, 2.5]`, `a in [-1.2, 1.2]`, `l, r in [0, 0.8]` match verbatim.
   - Anti-bypass coupling probes require `>= 1.5 mm` shift under a `+3.5 mm` stereo shift (fixed `enc`) and `>= 2.0 mm` shift during a complete optical outage under a `±4.5 mm` encoder bump — fair, physically grounded, and decisive against single-sensor bypasses.
