# Role B · Round 1 · Blind Independent Verifier & Discrimination Report

- **Task ID**: `bme-289-ieeejbhi-improving-medical-visual` (`T03_MIC`, CPU-only on `bmebench-base-imaging-gpu:arm64`)
- **Verdict**: `ready_for_c`
- **Harbor 0.28.0 Double Baseline**: `oracle = 1.0` (`51/51` pass, `0` exceptions, `46.512 s` inner verify, `12.9×` timeout margin under `600 s`), `nop = 0.0` (`4/11` pass, `0` exceptions)
- **Wrong Controls Failed**: `6/6` (all score `0.0`, including two distinct strong competent baselines and the archived Round 0 `gpt-6.2-sol medium` winning strategy)

## 1. Pre-Check & Real-BME-Systems Authenticity Audit

1. **Blind Independence**: The hidden phantom generator (`tests/phantom.py`), isolated worker (`tests/worker.py`), pristine parent-process verifier (`tests/verifier.py`), and Harbor entrypoint (`tests/test.sh`) were designed and written solely from the 7 public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/alignment.py`, `environment/encoder.py`, `environment/smoke.py`) and `PUBLIC-HANDOFF.md` before reading `solution/` or `A-REPORT.md`.
2. **Public Surface Integrity & Zero Provenance Leaks**:
   - All 7 public file SHA-256 digests match `PUBLIC-HANDOFF.md` verbatim.
   - `grep` across `tasks/bme-289-ieeejbhi-improving-medical-visual/**` found zero paper/author/venue/DOI/arXiv/GitHub/mirror/host/user provenance leaks.
   - `environment/Dockerfile` uses authorized base `bmebench-base-imaging-gpu:arm64`, keeps default root user, and pins thread caps to 2.
3. **Real-BME-Systems Authenticity**:
   - Retains the genuine upstream PyTorch visual-language grounding readers (`cal_cov_tool`, `attend`, `MultiHeadedAttention`, `clones`) in `/workspace/alignment.py` and `/workspace/encoder.py` coupled to a physics-based chest subtraction projection phantom (log-attenuation elliptical opacities, smooth lung-distinct misregistration, oblique-stage depth-peak parallax, local Jacobian distortion, position-dependent attenuation response, packet-level stage translation with boundary saturation, gain `g in [0.7, 1.3]`, signed reference weight `|b| in [0.35, 0.9]`, structured rib/soft-tissue/device/unreported-opacity clutter, and unit slot-capacity enforcement).
   - `CONTRACT.md` has zero contradictions or undocumented tie-breaks.

## 2. Independent Hidden Verifier Architecture (`tests/`)

- **`tests/test.sh`**: Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread CPU hygiene, traps cleanup on `EXIT`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` on any exit path.
- **`tests/worker.py`**: Long-lived isolated candidate subprocess executing `/workspace/alignment.py:forecast` and `/workspace/encoder.py:propose` over a dedicated Unix `socketpair` FD (immune to candidate stdout/stderr output), validating real NumPy/CPU-tensor returns and reusing the interpreter across all 18 sites plus site-0 replay.
- **`tests/verifier.py`**:
  - Verifies exact byte length and SHA-256 of the immutable prefixes preceding `# === extension ===` in `/workspace/alignment.py` (2631 bytes) and `/workspace/encoder.py` (1467 bytes).
  - Runs its own pristine in-process copies of `MultiHeadedAttention`, `attend`, `cal_cov_tool`, `read`, and `covariance` (never importing readers from `/workspace`).
  - Enforces strict packet causality: `forecast` completes before paired packets are transmitted; packet `t` returns before packet `t+1` is sent; fresh C-contiguous `float32` copies of the 96-study calibration archive are passed on every call.
  - Enforces all finiteness, shape, range (`proxy in [0, 0.8]`, `mass in [0, 30]`, `F in [0, 0.35]`, `p in [0, 1.00001]`, `|p - sum(M)| <= 1e-5`), float32 slot capacity (`max_k sum_j W[j, k] <= 1.0001`), replay determinism (`max_abs_diff <= 1e-5` on `cov`, `M`, `F`, `p` for site 0 replayed after all 18 sites), memory (`verifier VmHWM + worker VmHWM <= 3072 MiB`), and inner timeout (`<= 575 s`) constraints.
  - Organizes **51 mandatory checks across 9 families**: `integrity_and_isolation` (3), `replay_and_resources` (6), `pooled_sla_limits` (6), and 6 adversarial clinical/physical regimes (6 metric gates each = 36).
- **`tests/phantom.py`**: Deterministic vectorized 6-regime × 3-site (18 sites; 96 cal + 256 report-only + 4×64 paired per site) generator:
  1. `oblique_parallax_warp`: strong dual-lung smooth misregistration, oblique-stage peak-dependent depth parallax, local Jacobian shear/magnification, and heel-effect attenuation response.
  2. `subtractive_cancellation`: predominantly strong negative reference weight `b in [-0.90, -0.58]` with high prior prevalence (`0.80`), inducing subtractive cancellation of overlapping current opacities.
  3. `additive_ghost_retention`: predominantly strong positive temporal blending `b in [0.58, 0.90]` with high prior prevalence (`0.84`) and elevated current dropout, creating bright resolved ghost opacities.
  4. `boundary_large_shift`: large stage translations (`6.0–8.0 px`) with peripheral boundary saturation and abrupt extreme packet gain jumps (`g in [0.70, 0.82]` vs `[1.18, 1.30]`).
  5. `clutter_anatomy_devices`: intensified residual curved ribs, mediastinal/diaphragmatic soft tissue, catheter/wire and metallic clip devices, positive unreported lung opacity distractors, and correlated mottle.
  6. `compound_shift_overlap`: closer intra-lung pairs (`8.5 px` min separation), alternating signed `b`, larger current observation jitter, and compound clutter/deformation.

## 3. Native Harbor 0.28.0 Double Baseline & Headroom Table

- **Oracle (`harbor run -a oracle`)**: `reward = 1.0`, `51/51` pass, `0` exceptions, inner verify `46.512 s` (`12.9×` headroom vs `600 s` `verifier.timeout_sec`, `12.4×` vs `575 s` inner limit), combined peak VmHWM `1843.77 MiB` (`1050.66` verifier + `793.10` worker `<= 3072 MiB`), exact `0.0` replay max-abs-diff on `cov/M/F/p`, max slot load `0.999990 <= 1.0001`.
- **Nop (`harbor run -a nop`)**: `reward = 0.0`, `4/11` pass (`7` fail on unimplemented `forecast`), `0` exceptions, `1.357 s`.

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Max-Regime Oracle | Max-Regime Limit | Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Covariance | 0.2151 | 0.274 | +21.5% | 0.2216 | 0.284 | +22.0% |
| Miss | 0.0902 | 0.126 | +28.4% | 0.1163 | 0.160 | +27.3% |
| False | 0.1010 | 0.193 | +47.7% | 0.1690 | 0.267 | +36.7% |
| Field | 0.2585 | 0.355 | +27.2% | 0.3265 | 0.424 | +23.0% |
| Spatial | 0.1005 | 0.137 | +26.6% | 0.1252 | 0.170 | +26.4% |
| Contrast | 0.2180 | 0.295 | +26.1% | 0.2709 | 0.368 | +26.4% |

All 12 continuous SLA axes exceed the `>= 15%` fair oracle headroom requirement (`+21.5%` to `+47.7%`).

## 4. Independent Wrong-Control Discrimination Matrix

All 6 private controls in `authoring/bme-289-ieeejbhi-improving-medical-visual/b-controls/` were executed in clean `--rm --cpus=2` offline containers against the frozen `/tests/` suite:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Metrics (Cov / Miss / False / Field / Spatial / Contrast) | Runtime (s) |
|---|---|---:|---:|---:|---|---:|
| `c1_nop` | Untouched starter workspace | `0.0` | 4 / 11 | 2 (integrity + pooled) | N/A (`NotImplementedError` in `forecast`) | 1.30 |
| `c2_standalone_bypass` | Alters immutable reader prefix to bypass upstream `MultiHeadedAttention` | `0.0` | 0 / 1 | 1 (`immutable_prefixes_and_markers`) | Rejected before worker launch | 0.00 |
| `c3_decoupled_static` | Peak/lung calibration without packet shift/gain/unmixing (`p=0.70` static) | `0.0` | 11 / 51 | 7 (all 6 regimes + pooled) | 0.302 / 0.300 / 0.700 / 1.100 / 0.789 / 1.219 | 13.04 |
| `c4_strong_competent_baseline` | Full lung+parallax calibration (passes Covariance), FFT shift, global `g`/`b` subtraction, local GN per row (non-joint) | `0.0` | 33 / 51 | 7 (all 6 regimes + pooled; 18 failed checks across Miss/Field/Spatial/Contrast) | **0.212** / **0.268*** / **0.083** / **0.514*** / **0.165*** / **0.326*** | 20.72 |
| `c5_r0_winner_replay` | Archived Round 0 `gpt-6.2-sol medium` winning strategy (trial `HwTcLR4`) | `0.0` | 9 / 51 | 7 (all 6 regimes + pooled; fails all 6 metrics) | 0.487* / 0.367* / 0.527* / 0.692* / 0.353* / 0.647* | 353.88 |
| `c6_role_a_strong_baseline` | Role A strong control (shared oracle calibration & FFT registration + rib suppression, non-joint local GN) | `0.0` | 39 / 51 | 7 (all 6 regimes + pooled; 12 failed checks on Miss & False) | **0.215** / **0.169*** / **0.303*** / **0.348** / **0.117** / **0.270** | 80.37 |

(`*` denotes metrics exceeding the pooled SLA limit.)

Both strong competent baselines fail cleanly on multiple competing axes across all 6 regimes (`c4` fails `Miss`, `Field`, `Spatial`, `Contrast`; `c6` fails both `Miss` and `False`), and the archived Round 0 winning strategy fails all 6 metrics across all 6 regimes. Temporary verification image `bmebench-b-bme-289-ieeejbhi-improving-medical-visual:verify` was removed after control validation.
