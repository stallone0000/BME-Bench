# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-251-miccai-mind-the-detail-uncovering` (`T02_BIIP_TECH`, stack: `imaging-gpu`, deterministic CPU execution)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**
- **Harbor 0.28.0 Receipts Verified**: `oracle = 1.0` (`41/41` passed, `0` exceptions, `28.837 s`, `2146.68 MiB`) | `nop = 0.0` (`21/41` passed, `20` failed, `0` exceptions, `25.374 s`, `2030.72 MiB`)

---

## 1. Iron-Law Paper + Official Upstream Repo Grounding Audit (PASS)

- **Seed & Paper Verification**:
  - `seed_spec.json` confirms `pub_year = 2025` (MICCAI 2025; Springer 2026 bibliography entry in `PROVENANCE.md`).
  - `authoring/bme-251-miccai-mind-the-detail-uncovering/paper.pdf` exists on disk (valid PDF v1.5, 10 pages, 7,985,709 bytes; `pdfinfo` confirms title and authors).
  - `authoring/bme-251-miccai-mind-the-detail-uncovering/paper.txt` exists on disk (26,389 bytes `>= 14,000` chars).
  - `PROVENANCE.md` explicitly maps paper sections/equations/algorithms (§3.1 Eq 1, §3.2 DC/Eq 2/Alg 1/Eq 3, §3.3 Eq 4, §3.4, §§4–6) to upstream repo files (`sdr/physics.py`, `sdr/method.py`, `sdr/detector.py`, `sdr/boxes.py`, `sdr/data.py`, `sdr/synthetic.py`) and clearly delineates Round-1 benchmark extensions.
- **Official Upstream Repo Verification**:
  - `authoring/bme-251-miccai-mind-the-detail-uncovering/upstream-repo/` exists with verified `HEAD` commit `fa01135ae6032375771bbb30f70a81cbc4599ddf` (exact match to `seed_spec.json` and `PROVENANCE.md`).
  - Substantive upstream code integration on the critical execution path confirmed by direct source comparison:
    - `environment/physics.py` directly adapts `sdr/physics.py` (`fft2c`, `ifft2c`, `MulticoilMRI.forward/adjoint/replace_measured`, `conjugate_gradient`, with Hermitian complex inner-product correction documented in `PROVENANCE.md`).
    - `environment/engine.py` directly adapts `sdr/method.py` (`_data_consistent`, `_project`, sequential ROI feature distance repulsion with autograd through 5-iteration CG data consistency and k-space replacement).
  - Role B verified `standalone-bypass` (`r1_ctrl2_standalone_bypass.py`) fails with `reward = 0.0` via SHA-256 verification and runtime reference/hook-count tamper detection in `tests/worker_runner.py`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/*`)**:
  - Full case-insensitive regex scan confirmed **zero** paper titles, authors, venues (`MICCAI`), DOIs, arXiv/bioRxiv IDs, or GitHub/GitLab URLs (upstream attribution URLs in `sdr/physics.py` were cleanly stripped from `environment/physics.py`).
  - All 8 SHA-256 digests in `PUBLIC-HANDOFF.md` verified byte-for-byte against `tasks/bme-251-miccai-mind-the-detail-uncovering/`.
  - No task-root `README.md`, `__pycache__`, or stray files present.
- **Entire Task Tree (`tasks/bme-251-miccai-mind-the-detail-uncovering/`)**:
  - Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Hygiene**:
  - `version = "1.0"`, `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit (PASS)

- **Authentic Biomedical Imaging Computation**: Executes genuine multi-coil parallel Cartesian MRI SENSE forward/adjoint/k-space-replacement and 5-step CG data consistency (`physics.py` + `engine.py`) coupled with inverse recovery of complex multiplicative drift, residual registration displacement (`disp · ∇P`), local off-resonance quadrature phase `Q`, and signed focal contrast changes `D` under 3–4 coil undersampling (17–25 lines: uneven, asymmetric, nearly periodic) with heteroscedastic line noise and multi-box row folding, plus closed-loop contrast bracketing through CG-DC (`Search.start` + 4× `Search.update`). Neither a toy stdin/stdout puzzle nor a generic black-box `model.fit()` wrapper.
- **Container & Resource Compliance**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64` (present locally, 9.17 GB), keeps default root user, sets deterministic thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), and copies only `*.py` and `CONTRACT.md`. No `docker-compose.yaml` required since `gpus = 0` (CPU-only execution).
  - 100% offline deterministic execution (`0.000e+00` replay diff in both reverse-batch and isolated single-slice fresh-process replays).
  - Peak container memory in Harbor oracle run: `2146.68 MiB <= 3072 MiB` (`<= 3 GiB`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **No Algorithm Leakage / Anti-Shortcut**: `CONTRACT.md` precisely states the interface, forward operator, generative physics, exact double-precision loss definitions, and acceptance criteria without leaking the oracle's solver architecture (polynomial field projection, coupled Gauss-Newton focus parametrization, third-order Hermite refinement, or Neumann DC pre-compensation).
- **100% Fairness & Headroom**:
  - Every tested metric, convention, hard limit, extra probe, replay tolerance, timeout, and memory ceiling is explicitly specified in `instruction.md` + `environment/CONTRACT.md`.
  - Oracle passes all 25 continuous SLA cells with headroom from **`+16.19%`** (`stratum_3_bracket`) to **`+41.20%`** (`stratum_2_residual`), and pooled headroom `+19.99%–+33.75%`, exceeding the `>= 15%` fair oracle headroom requirement.
  - Verifier timeout (`600 s`) provides a **`20.8×`** margin over oracle verifier runtime (`28.837 s`), avoiding flaky host-load failures.
- **Discrimination & Round-1 Progression**:
  - Role B tested 6 wrong controls (`b-controls/r1_*.py` and `a-controls/r0_winner/method.py`), all failing `0.0`:
    - `ctrl1_nop` (`0.0`, 21/41, fails 5 families)
    - `ctrl2_bypass` (`0.0`, tamper detected, fails all 8 families)
    - `ctrl3_decoupled` (`0.0`, 21/41, fails 5 families)
    - `ctrl4_strong_baseline` (246-line joint row-decoupled SENSE + drift/disp + complex D/Q + 2D Laplacian Tikhonov + CG-DC pre-compensated bracketing): **`0.0`** (21/41, fails all 4 strata + pooled)
    - `ctrl6_strong_irls_l1` (263-line upgraded IRLS heteroscedastic line reweighting + smooth L1 + L-BFGS + DC pre-compensation): **`0.0`** (21/41, fails all 4 strata + pooled)
    - `ctrl5_r0_winner` (archived 452-line Round-0 winning strategy from `HARBOR-SOL62M-R0.json`): **`0.0`** (17/41, fails all 4 strata and all 5 pooled axes)
- **Oracle Integrity (`solution/solve.sh`, `solution/search.py`)**: Cleanly copies `search.py` to `/workspace/method.py`; deterministic CPU implementation using only slice inputs and `physics.MulticoilMRI`; zero access to `/tests/` or hidden data.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Checked actual Harbor 0.28.0 receipts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` and verified timestamps (`oracle`: `16:14:20–16:15:08`, `nop`: `16:15:12–16:15:56`) post-date the latest modification of all task/test files (`tests/hidden_gen.py` at `16:14:19`):

| Run | Trial Directory | `reward.txt` | `exception_info` | `results.json` Checks | Verifier Elapsed | Peak Memory |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `bme-251-miccai-mind-the-detail-u__xrHDESD` | **`1.0`** | `null` | **41 / 41 passed** (8/8 families) | `28.837 s` | `2146.68 MiB` |
| **Nop** | `bme-251-miccai-mind-the-detail-u__vgmKMno` | **`0.0`** | `null` | **21 / 41 passed** (20 failed across S1–S4 & Pool) | `25.374 s` | `2030.72 MiB` |

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

Directly cross-checked 4 subtle verifier assertions against `CONTRACT.md`:
1. **Discrete gradient `G(Z)` for `Edge` loss (`tests/run_verifier.py` L166–171)**: Computes forward differences right `(Z[:, 1:] - Z[:, :-1])` and down `(Z[1:, :] - Z[:-1, :])` masked strictly by `R[:, 1:] & R[:, :-1]` and `R[1:, :] & R[:-1, :]` (both pixels in `R`, each edge once, no wrap/padding), divided by `‖G(D)‖` in `complex128`. Exact match to `CONTRACT.md`.
2. **Active-box `Bracket` formula (`tests/run_verifier.py` L176–192)**: Restricts to each active box `B`, computes `q(Z) = Re(sum(conj(D_B)*(Z_B - T_B))) / ‖D_B‖²`, sorts `(lo, hi)` independently per box, computes `W_B = 0.5*(U_B - V_B)`, evaluates `max(|lo + 0.20|, |hi - 0.20|) + 0.15 * min(‖W_B - 0.20 D_B‖, ‖W_B + 0.20 D_B‖) / ‖D_B‖`, averages across active boxes, and adds `0.10 * detail`. Exact match to `CONTRACT.md`.
3. **Thresholds, Hard Limits, and Replay Tolerance (`tests/run_verifier.py` L30–43, L215–227)**: All 25 stratum/pooled upper bounds, hard per-image limits (`‖Z−P‖ ≤ 2.49`, `‖AZ−y‖ ≤ 0.258`), and fresh-process replay check (`max_diff <= 1e-4` in `complex64`, minimized over `{same, swap}` pair ordering) match `CONTRACT.md` identically.
4. **Generative Physics & Extra Probes (`tests/hidden_gen.py`)**: Uses `np.gradient(P, axis=(0, 1))` (unit-pixel centered differences, one-sided at boundaries), reference phasor `phi = P/|P|` (1 at zero), `‖T−P‖ ≤ 1.831` asserted, coil maps normalized to `sum(|S|²) == 1` in `float32`, line noise RMS in `[0.00130, 0.00255]` with outliers `<= 2.8×` (within `0.0013–0.0027`, `<= 3×`), and all 4 extra probes (`probe_boundary_boxes`, `probe_wrapped_phase`, `probe_thin_focus` at `0.56 px`, `probe_box_reordering`) evaluated strictly against hard limits and resource budgets.

---

## Final Decision

All mandatory audit gates pass with **zero real defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
