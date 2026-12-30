# Role C Independent Engineering, Real-Systems & Anonymity Audit (`ready_for_luna`)

- **Task ID**: `bme-139-miccai-distilling-temporal-coheren` (`T03_MIC`, `imaging-gpu`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Verification

| Check | Status | Verified Evidence |
|---|---|---|
| Publication year (`2025` or `2026`) | PASS | `seed_spec.json`: `pub_year = 2026` (MICCAI 2026, `arXiv:2606.31198v1`). |
| `paper.pdf` valid PDF on disk | PASS | `authoring/.../paper.pdf` -> valid PDF 1.7, 11 pages, 888,375 bytes (`pdfinfo` verified). |
| `paper.txt` >= 14,000 chars on disk | PASS | `authoring/.../paper.txt` -> 31,524 bytes (4,399 words, 824 lines). |
| `upstream-repo/` exact `head_sha` | PASS | `git rev-parse HEAD` == `70c2a742619b805201c9a4640ceae51fe48cbf4a` (`https://github.com/dydevelop/dtc-trus`). |
| `PROVENANCE.md` section-to-code map | PASS | Maps paper §§1–2, Figs 1 & 4, §§3.1–3.5, Eqs 1–5, §§4.1–4.3 directly to `vid_main_flip_kd_proto_ddp.py`, `src/utils/losses.py`, `src/utils/ultrasound_flow.py`, `src/utils/util.py`, and `src/dataloader/temporal_dataset_ddp.py` (all verified present in `upstream-repo/`). |
| Substantive source integration on critical path | PASS | `environment/src/utils/losses.py` (`BCEDiceLoss`, whitespace-only diff vs upstream), `environment/src/utils/util.py` (`_warp_with_flow`, `warp_image_with_flow`, `warp_feature_with_flow`), `environment/src/engine.py` (`knowledge_distillation_loss`, `masked_avg_pool`, `get_adaptive_threshold`, `pair_losses` with NOC-weighted temporal consistency and warped local FG / unwarped global BG prototype cosine losses), and `environment/src/utils/ultrasound_flow.py` (upstream bilateral/CLAHE/Farneback starter). All 6 fixed modules are SHA-256 locked (`tests/sources.sha256` matches 8/8 starter files); `standalone-bypass == 0.0`. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Task directory scan** (`tasks/bme-139-miccai-distilling-temporal-coheren/`): Ran case-insensitive regex scans across all files (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title/phrases (`distilling temporal`), all 8 author names, venue (`MICCAI`), arXiv/bioRxiv IDs (`2606.31198`), DOIs, dataset names (`TRUS-V`, `SUN-SEG`), GitHub/GitLab URLs and repo slugs (`dtc-trus`, `dydevelop`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`tuna.tsinghua`, `hf-mirror`, etc.). **Result: 0 matches (100% clean).**
- **`task.toml` metadata & schema**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, no `[verifier.environment]`, `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Authentic BME computation**: Genuine transrectal ultrasound (TRUS) B-mode speckle-tracking tissue deformation estimation (`src/utils/ultrasound_flow.py:register`) and soft supervision repair (`src/train.py:repair`) feeding into a fixed upstream-derived 4-loss temporal-coherence distillation adaptation engine (`src/engine.py:adapt`), evaluated on unseen single-frame deployment sweeps with zero temporal context across 16 physically distinct ultrasound degradation regimes (12 additive pulse-echo + 4 multiplicative scattering regimes: motion/compression/flexure/torsion, speckle decorrelation, moving acoustic shadows, deep shadow, reverberation/double-echo, weak capsule, lobulated anatomy, compound drift).
- **Container & resource compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, preserves default `root` user, sets deterministic single-thread env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`).
  - Runs 100% offline (`network_mode = "no-network"`, `CUDA_VISIBLE_DEVICES=""`), deterministic across repeats, peak RSS `1,240,424,448 B` (`1.16 GiB <= 3 GiB` watchdog enforced in `verify.py`), verify runtime `45.82 s` (`13.1×` below `600 s`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Anti-shortcut & non-leakage**: Not a self-fuzzable exact-output puzzle or convex KKT problem. `CONTRACT.md` defines coordinate/sampler conventions, phantom physics characteristics, fixed adaptation operator semantics, and exact evaluation metrics/ceilings without leaking closed-form solver recipes (does not prescribe normalized block matching, symmetric-gradient Gauss-Newton, temporal-difference eigenspace splitting, radial harmonic regularization, or bidirectional composed flow compounding).
- **Oracle anti-cheat check**: Inspected `solution/solve.sh`, `solution/registration.py`, and `solution/repair.py`. Completely self-contained NumPy/SciPy/OpenCV/PyTorch physics-based algorithms; zero `/tests/` access, zero external I/O, zero cheating.
- **Strong baseline failure**: Verified Role B's Round-3 wrong-control matrix (`b-controls/r3/*`): `nop=0.0`, `bypass=0.0`, `static=0.0`, `tamper=0.0` (0700 root-locked `/tests` + uid 65534 worker blocks leak/forge), `strong3=0.0`, plus **3 genuinely competent baselines** (`strong2`, `a_strong`, `prior_strong`) all score **`0.0`**. Specifically inspected `b-controls/r2-src/strong2` (OpenCV DIS optical flow with forward-backward consistency weights + multiscale robust Gauss-Newton quadratic refinement + normal-profile ridge regression + bidirectional temporal compounding): it still fails `0.0` (`119/146`, failing 4/5 pooled axes and 5 regimes on `>= 2` axes: `weak_capsule`, `deep_shadow`, `reverberation`, `scatter`, `compound`).
- **Oracle headroom & multi-seed stability**:
  - Pooled headroom on frozen 128-case hidden suite: **16.57% – 23.44%** across all 5 axes (`motion` 19.00%, `supervision` 16.57%, `overlap` 23.44%, `flicker` 20.78%, `tail` 23.23%).
  - Worst-regime headroom on frozen 128-case hidden suite: **16.71% – 23.49%** across all 5 axes (all strictly `>= 15%`).
  - 5/5 independent 128-case seed sweeps pass `146/146`.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Inspected actual Harbor 0.28.0 artifacts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` and confirmed `b-round3-freeze.sha256` (`6/6 OK`) plus timestamps (`tests/*` finalized `08:01:59`, Harbor oracle completed `08:04:18`, Harbor nop completed `08:04:43`):

- **Oracle** (`bme-139-miccai-distilling-temporal-coheren-oracle/bme-139-miccai-distilling-tempor__6JFsiCZ`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `agent_info.name: "oracle"`
  - `verifier/results.json`: `counts = {"total": 146, "pass": 146, "fail": 0}`, `error: null`, `peak_bytes = 1240424448` (`1.16 GiB`), pooled metrics `[0.029161, 0.016268, 0.013704, 0.028917, 0.128198]`, worst-regime (`scatter`) `[0.140127, 0.025821, 0.017598, 0.070581, 0.165471]`.
- **Nop** (`bme-139-miccai-distilling-temporal-coheren-nop/bme-139-miccai-distilling-tempor__7aZXxoJ`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `agent_info.name: "nop"`
  - `verifier/results.json`: `counts = {"total": 146, "pass": 0, "fail": 146}`, `error: "source integrity"`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Current-grid displacement sign & bilinear pull alignment**:
   - `CONTRACT.md` specifies pixel `(x, y)` on frame `k+1` samples frame `k` at `(x - flow[k,0,y,x], y - flow[k,1,y,x])` with bilinear interpolation, border padding, and `align_corners=True`.
   - Verified exact match in `environment/src/utils/util.py` (`grid = base_grid - flow_norm`, `F.grid_sample(..., align_corners=True)`), `tests/phantom.py` (`[x - X - C*px + S*py, y - Y - S*px - C*py]`), and `tests/multiplicative.py` (`[X - (oc*d - os*q + ox), Y - (os*d + oc*q + oy)]`).
2. **Jacobian determinant stencil**:
   - `CONTRACT.md` specifies `(1 - u_x)(1 - v_y) - u_y v_x` with unit-spacing centered differences in the interior and first-order one-sided differences on outer edges/corners, bounded in `[0.55, 1.55]`.
   - Verified exact match in `tests/verify.py`: `dy, dx = np.gradient(flow, axis=(2, 3))` (default `edge_order=1`, unit spacing), `det = (1 - dx[:, 0]) * (1 - dy[:, 1]) - dy[:, 0] * dx[:, 1]`, checked via `low >= .55 and high <= 1.55`.
3. **5-axis metrics, band inclusivity, quantile index, and inclusive caps**:
   - Verified exact match between `CONTRACT.md` and `tests/verify.py` for: Motion (`z[1:] >= -5`), Supervision (`np.abs(z) <= 3`, `scipy.special.expit`), Overlap (`(mask^ref).sum((1,2))/(a+b)`, per-frame `<= 0.065`, area ratio `<= 0.10`), Flicker (pulled via `true_flow`, `band[1:]`), Tail (`ceil(0.95*(len(tail)-1))`), float64 regime/pooled aggregation over `16 × 8 = 128` cases, and inclusive caps `pool = [0.036, 0.0195, 0.0179, 0.0365, 0.167]` and `limits = [0.180, 0.031, 0.0230, 0.086, 0.214]`.
4. **Flipped-view round-trip**:
   - `tests/verify.py` sends `cal[2][:,:,::-1]` to `worker.py`; `src/pipeline.py` reverses axis `-1` (`np.flip(flipped, -1).copy()`) before `repair`; `verify.py` passes original-grid `cal[2]` to `adapt`. Exact match with `CONTRACT.md`.

---

## Conclusion

All hard gates (paper/repo provenance, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut & fairness, strong baseline discrimination, and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts) pass cleanly with **0 defects** and **96/100**. Approved as **`ready_for_luna`**.
