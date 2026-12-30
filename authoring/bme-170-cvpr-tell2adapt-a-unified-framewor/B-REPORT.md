# BME-Bench v1.0 — Role B Independent Verifier & Adversarial Validation Report (Round 1)

**Task ID:** `bme-170-cvpr-tell2adapt-a-unified-framewor`  
**Theme / Stack:** `T03_MIC` / `imaging-gpu` (CPU execution: `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)  
**Status:** `ready_for_c`

---

## 1. Pre-Check: Blind Independence, Anonymity & Real-BME-Systems Authenticity

All pre-checks were completed strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) prior to inspecting `solution/` or `A-REPORT.md`:

- **Day-1 Anonymity & Zero Provenance Leaks:** Scanned `instruction.md`, `task.toml`, `environment/**`, and the newly authored `tests/**` for seed paper titles, author names, venues, arXiv/DOI/GitHub URLs, local usernames, host paths, and mirror URLs. Zero leaks found (only standard Apache-2.0 URLs in `LICENSE` and the neutral third-party attribution in `NOTICE`). All 10 public SHA-256 checksums matched `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container & Harbor Compliance:** `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets single-threaded BLAS/OMP variables, and does not include a separate `tests/Dockerfile`.
- **Real-BME-Systems Authenticity:** The task extends the pinned cardiac `ComponentRefiner` (`component.py` + `cardiac.json` Beta priors) via `cine.reconstruct(...)` to solve a coupled 3-plane simultaneous multi-slice (SMS) cardiac cine MR reconstruction problem with calibrated symmetric tridiagonal slice cross-talk, Rician magnitude noise, longitudinal navigator shortening `h[t]`, exact slab myocardial volume conservation (`<= 0.001`), multi-plane mimic disambiguation, and 5 simultaneous biomechanical/imaging SLAs across 6 regimes of 36 studies each.
- **Contract Consistency:** `CONTRACT.md` specifies exact indexing (`f = zT + t`), ray conventions (`theta = 2*pi*j/72`), periodic linear rasterization, continuous midpoint quadrature, hard geometry and conservation checks, and unrounded acceptance limits with zero ambiguities or contradictions.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The verifier runs freshly inside the Harbor `main` container via `/tests/test.sh` (with `trap cleanup EXIT`, offline `allow_internet = false`, `OPENBLAS_NUM_THREADS=1`, writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`):

- `tests/test.sh`: Shell wrapper enforcing thread limits, temporary directory cleanup, and guaranteed `results.json` / `reward.txt` emission.
- `tests/metrics.py`: Exact `float64` evaluator for all hard geometry invariants (`r_in >= 3`, `r_out <= 33`, `r_out - r_in >= 1.5`, cyclic `|diff| <= 4`, image boundary margin, non-empty rasterized masks), exact slab myocardial volume conservation (`<= 0.001`), exact association (`<= 6 px` unique target centroid), and all 5 quantitative metrics (LV Dice loss, Wall Dice loss, Emptying-rate error, Sector thickness error, Through-plane slope error).
- `tests/physics_gen.py`: Completely independent deterministic 3-plane cardiac MR slab simulator using $K=4$ Fourier continuous endocardial/epicardial surfaces, exact quadratic transmural thickness scaling for slab myocardial volume conservation (verified `max_target_cons <= 5e-14` after 44-iteration bisection ray intersection about displaced `target_centers`), analytical subpixel partial-volume anti-aliasing + 1-px Gaussian PSF blur, spatial receive coil gain, intraluminal dark papillary bundles, moving low-contrast bands, single-plane broad-sector dual-interface dropout, symmetric tridiagonal SMS cross-talk `u = mixing[t] S`, Rician magnitude noise, correlated displaced coarse labels, protocol-shifted confidence, and 0–2 pulsating mimics with verified slab-level identifiability under `cardiac.json`.
- `tests/evaluate.py`: Orchestrates **11 verification families (244 total cases)**:
  1. `integrity_antibypass` (10 cases): SHA-256 verification of immutable supplied files (`cine.py`, `cardiac.json`, `CONTRACT.md`, `LICENSE`, `NOTICE`, `smoke.py`), exact byte-prefix SHA-256 of `component.py` up through `# === CINE EXTENSION ===`, static hidden-path check, and runtime execution-path spy proving `cine.reconstruct` executes `ComponentRefiner.refine` (`3*T` calls), `associate` (1 call), and `delineate` (1 call) in order.
  2. `determinism_readonly` (2 cases): Reverse-order `(A, B)` vs `(B, A)` execution on read-only (`writeable=False`) inputs verifying unmodified input digests and bit-identical outputs.
  3. `boundary_stability` (8 cases): Extreme contract corners (`64x64 T=10`, `192x192 T=16`, non-square `144x72` & `72x152`, `s=1.2/2.0`, `dt=0.04/0.11`, `h=6.0/10.0`, `mixing=I` vs off-diag `0.25`, 1 vs 3 candidates).
  4. `regime_0_sms_crosstalk_taper` (36 studies + 1 SLA gate): Heavy time-varying SMS cross-talk (`0.18–0.25`) + strong apical-to-basal conical taper (`2.4–3.8 px/layer`) and bullet curvature.
  5. `regime_1_sector_dropout_coupling` (36 studies + 1 SLA gate): Broad single-plane dual-interface contrast dropout (`~52–78°` over `55–72%` of cycle) aligned with `2–3 px` coarse label displacement.
  6. `regime_2_mimic_protocol_shift` (36 studies + 1 SLA gate): Persistent pulsating mimic dominating `log_score` across an entire single layer + frame flips + over/under-confident protocol-shifted probability maps.
  7. `regime_3_longitudinal_redistribution` (36 studies + 1 SLA gate): Strong longitudinal shortening (`18–25%`), interlayer myocardial redistribution (`14–23%`), and pronounced regional dysfunction (`45–72%` hypokinesia/phase lag).
  8. `regime_4_papillary_low_contrast_bands` (36 studies + 1 SLA gate): Two intraluminal dark papillary bundles + drifting low-contrast artifact bands + steep spatial receive gain (`±17–24%`).
  9. `regime_5_combined_stress_boundary` (36 studies + 1 SLA gate): Combined multi-mechanism stress across wide `(H, W, T, s, dt)` ranges and arbitrary phase-0 shifts.
  10. `pooled_sla` (1 gate over 5 pooled axes): Arithmetic mean of the 6 regime means checked unrounded against `CONTRACT.md` pooled limits.
  11. `resource_budget` (1 case): Peak process RSS `<= 3 GiB`.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`:** `reward.txt = 1.0`, `244/244` cases passed, `0` Harbor exceptions, verifier elapsed **`109.362 s`** (total Harbor runtime `2m 08s`; `verifier.timeout_sec = 600 s = 5.49×` verify time `>= 4×`), peak RSS **`554.14 MiB`** (`<< 3072 MiB`), max conservation error **`1.11e-15`** (`<< 0.001`).
- **`nop`:** `reward.txt = 0.0`, `9/20` cases passed (`NotImplementedError` cleanly trapped), `0` Harbor exceptions, verifier elapsed **`0.304 s`** (total Harbor runtime `22 s`).

### Oracle Accuracy & Fair Headroom Table (`>= 15%` on all 10 continuous gates)

| Continuous Axis | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle | Regime Limit | Worst-Regime Headroom | Binding Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| LV loss | 0.00847 | 0.01120 | **+24.42%** | 0.01017 | 0.01310 | **+22.37%** | `regime_4_papillary_low_contrast_bands` |
| Wall loss | 0.01913 | 0.02300 | **+16.81%** | 0.02191 | 0.02690 | **+18.54%** | `regime_4_papillary_low_contrast_bands` |
| Emptying-rate error (1/s) | 0.03493 | 0.04480 | **+22.03%** | 0.03910 | 0.05260 | **+25.66%** | `regime_5_combined_stress_boundary` |
| Sector thickness error (mm) | 0.20429 | 0.27000 | **+24.34%** | 0.24814 | 0.32200 | **+22.94%** | `regime_5_combined_stress_boundary` |
| Through-plane slope error | 0.02421 | 0.03700 | **+34.56%** | 0.02691 | 0.04450 | **+39.52%** | `regime_0_sms_crosstalk_taper` |

---

## 4. Adversarial Wrong-Control Discrimination Matrix (`6/6` Failed `0.0`)

All controls were stored privately under `authoring/bme-170-cvpr-tell2adapt-a-unified-framewor/b-controls/r1/` and evaluated inside Docker (`--rm --cpus=2`, single-threaded BLAS/OMP) against the exact frozen `/tests/test.sh`:

| Control | Description | Reward | Cases Passed | Pooled Metrics / Failure Mode | Regimes Failed |
|---|---|---:|---:|---|---:|
| 1. `nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 9 / 20 | Fails runtime pipeline (`NotImplementedError`) | 6 / 6 |
| 2. `standalone_bypass` | Modifies `component.py` prefix to bypass `refine` Beta scoring; returns stationary circles | **0.0** | 12 / 244 | Fails `integrity_component_prefix` SHA-256 + association + conservation (`0/216` hard) | 6 / 6 |
| 3. `decoupled_naive` | Frame-wise argmax `log_score`, no cross-talk unmixing, raw label tracing without conservation | **0.0** | 12 / 244 | Fails association on mimic flips/dominated layers + conservation (`0/216` hard) | 6 / 6 |
| 4. `strong_competent` | Bug-free independent classical pipeline: exact 3D+T cyclic slab Viterbi DP (`100%` association), exact `inv(mixing[t])` unmixing, subpixel parabolic gradient peak picking, weighted $K=5$ Fourier + cyclic smoothing, exact quadratic volume conservation (`216/216` hard) | **0.0** | 237 / 244 | Fails **5/5** pooled axes: LV=`0.01394`, Wall=`0.04444`, Rate=`0.18057`, Thick=`0.48781`, Slope=`0.04415`; fails 3–5 axes per regime | 6 / 6 |
| 5. `r0_winner` | Archived Round 0 winning strategy (`a-controls/r0_winner/component.py`) | **0.0** | 12 / 244 | Fails hard myocardial volume conservation across all regimes (`~3.4–5.7% >> 0.1%`, `0/216` hard) | 6 / 6 |
| 6. `a_strong_baseline` | Role A upgraded Round-0-winner baseline (cross-talk unmixing + paired subpixel fit + through-plane pooling + volume balance; `216/216` hard) | **0.0** | 237 / 244 | Fails pooled & every single regime on emptying-rate (`0.10204` vs `0.04480` pooled / `0.05260` regime) | 6 / 6 |

---

## 5. Hygiene Verification

- Temporary verification Docker image `bmebench-b-bme-170-cvpr-tell2adapt-a-unified-framewor:verify` removed via `docker rmi -f`; zero orphaned containers left running.
- Zero control scripts or authoring files placed inside `tasks/bme-170-cvpr-tell2adapt-a-unified-framewor/`.
- Ready for Role C review (`status: ready_for_c`).
