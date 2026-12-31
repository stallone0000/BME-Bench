# Role B Independent Verification Report · Round 1 (`bme-273-acmmm-to-remember-to-adapt-to-pree`)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed and implemented the complete hidden verifier (`tests/phantom.py`, `tests/worker.py`, `tests/evaluator.py`, `tests/test.sh`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) before reading `solution/` or any Round 0 archives.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified exact SHA-256 parity with `PUBLIC-HANDOFF.md` across all 8 distributed files and scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**` — zero paper title, author, venue, DOI, arXiv, GitHub, username, hostname, internal path, or mirror leaks found.
- **Container & Base Image Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64` and retains default `root` user for Harbor Codex compatibility.
- **Real-BME-Systems Authenticity**: Verified that `/workspace/trainer.py` (`RppgEstimatorTrainer.continue_tta` with Fisher-matrix selective freezing, spatial leave-two-adjacent-patches-out crop pseudo-labeling, gradient-cosine weighting, and student/teacher EMA) and `/workspace/utils/util.py` (`cal_psd_hr` / `single_psd_hr`) authentically embed the upstream rPPG continual test-time adaptation engine into an unlabeled optical pulse-calibration systems task with non-stationary scene-wide illumination/tracking drift, multi-setup returns, persistent vs transient local patch tracking errors, preview tile errors, correlated heterogeneous detector noise, and residual-update preemption.
- **Contract Consistency**: Cross-checked every formula in `CONTRACT.md` (`single_psd_hr` 40–179 bpm Hanning DFT, `continue_tta` exact update order, 12 regimes × 24 streams × 12 pairs = 3,456 scored pairs, per-pair gain guard `[0.2, 1.8]`, probe streams `A -> B -> A` replay tolerance `<= 1e-12`, memory cap `3072 MiB`, source integrity outside `# BEGIN EDIT` / `# END EDIT`). No contract ambiguity or contradiction found.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- **`tests/test.sh`**: Entrypoint setting `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, creating `/logs/verifier`, cleaning temporary state via `trap cleanup EXIT`, and guaranteeing valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` on any crash.
- **`tests/worker.py`**: Isolated child subprocess importing `utils.util.observations` and `trainer.propose` once from `/workspace`, communicating strictly over binary framed `stdin`/`stdout` RPC (`RESET`, `STEP`, `QUIT`), never receiving latent factors (`a`, `L`, `M`, `E`, `D`), measurement traces, regime labels, or scores.
- **`tests/evaluator.py`**: Parent verifier performing:
  1. Byte-exact non-editable source integrity checks on `/workspace/trainer.py` and `/workspace/utils/util.py` after universal newline normalization (anti-bypass / anti-tamper).
  2. Independent execution of verbatim reference `RppgEstimatorTrainer.continue_tta` and `single_psd_hr` inside the parent process (immune to worker-side monkey-patching).
  3. Two independent probe streams executed in order `A -> B -> A` with resets, verifying proposal validity (`shape=(10,3)`, finite, `||b||_F <= 2`), committed head finiteness, and deterministic replay (`max_abs_diff <= 1e-12`).
  4. Full 12-regime × 24-stream × 12-pair (3,456 scored pairs) evaluation enforcing per-pair clinical gain guard `g = a^T v in [0.2, 1.8]`, all 60 per-regime ceilings, all 5 pooled ceilings (exact unrounded comparison), and combined evaluator + worker peak RSS `<= 3072 MiB`.
- **`tests/phantom.py`**: Independent deterministic generator spanning 12 distinct adversarial optical/clinical regimes (70 total mandatory verifier checks: 2 source integrity + 1 probe replay determinism + 1 clinical gain guard + 1 memory budget + 60 per-regime checks + 5 pooled checks):
  1. `R01_single_setup_drift`: Persistent setup with continual scene-wide transfer drift.
  2. `R02_abrupt_return_2setups`: Two distinct optical setups alternating and returning abruptly.
  3. `R03_three_setups_cycling`: Three distinct optical setups cycling and returning with persistent state recall.
  4. `R04_silent_light_dropout`: Frequent calibration-silent illumination modes returning at full strength in measurement.
  5. `R05_silent_motion_dropout`: Frequent calibration-silent scene-wide tracking modes returning bursty in measurement.
  6. `R06_heavy_local_tracking`: 6–7 affected skin patches, high local measurement RMS (6.5–10.0), minimal persistent spikes (2–3 after visit 1).
  7. `R07_dense_preview_tile_errors`: Dense isotropic preview tile errors (6–8/region, magnitudes 24–43) across all 10 regions including references.
  8. `R08_correlated_hetero_noise`: Strong positive/negative intra-region RGB correlations (`|rho| in [0.76, 0.92]`) and heterogeneous patch variances (`0.24–1.50`).
  9. `R09_band_edge_low_hr`: Low band-edge bradycardic perfusion (`40–56 bpm`) with strong 2nd/3rd harmonics and overlapping interferers.
  10. `R10_band_edge_high_hr`: High band-edge tachycardic perfusion (`142–159 bpm`) with mid-band interference and setup switches.
  11. `R11_heterogeneous_camera_optics`: Wide camera RGB sensitivity shifts (`R: 0.24–0.58`, `B: 0.14–0.44`) and strong regional skin heterogeneity (`0.45–1.60`).
  12. `R12_combined_nonstationary_stress`: Simultaneous multi-setup returns, calibration dropouts, heavy local tracking, dense tile errors, and correlated noise.

## 3. Discrimination Control Matrix (Full 24 Streams/Regime = 3,456 Scored Pairs)

All private control scripts live in `authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/b-controls/`. Six independent wrong controls — including a genuinely strong Round 1 competent baseline and the archived Round 0 `gpt-6.2-sol medium` winning strategy — all failed `reward = 0.0`:

| Control | Description | Reward | Passed / Total | Pooled Gain (`<=0.0102`) | Pooled Light (`<=0.082`) | Pooled Motion (`<=0.077`) | Pooled Noise (`<=0.279`) | Pooled Spec (`<=0.0297`) | Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `2 / 3` | — | — | — | — | — | Unimplemented `NotImplementedError` |
| `ctrl2_standalone_bypass` | Attempts to bypass `continue_tta` in `trainer.py` | `0.0` | `1 / 2` | — | — | — | — | — | Caught by `source_integrity_trainer` |
| `ctrl3_memoryless_decoupled` | Per-clip robust SVD + local spike nulling, no memory or preemption | `0.0` | `4 / 70` | `0.36371` | `0.90952` | `1.74568` | `0.61265` | `0.54053` | Fails clinical guard, all 12 regimes & all 5 pooled SLAs |
| `ctrl4_strong_competent_r1` | Multi-setup bank + DCT 3×3 block GLS + ridge-masked subspace + collinear `>=5` spike clustering + `0.8*student` preemption (without cross-region factor repair, 2–4 spike persistent landmark recall, or `29/k` EIV DOF debiasing) | `0.0` | `43 / 70` | `0.01050` | `0.06722` | `0.76419` | `0.17893` | `0.23544` | Passes Light & Noise, fails 27 checks across all 12 regimes + pooled SLA on Gain, Motion & Spectrum |
| `ctrl5_r0_winner` | Archived Round 0 `gpt-6.2-sol medium` winning strategy | `0.0` | `17 / 70` | `0.45707` | `0.96628` | `1.20933` | `0.24995` | `0.68206` | Fails clinical guard, all 12 regimes & 4/5 pooled SLAs |
| `ctrl6_r0_oracle` | Archived Round 0 oracle | `0.0` | `17 / 70` | `0.67702` | `0.82012` | `1.08976` | `0.17446` | `0.74654` | Fails clinical guard, all 12 regimes & 4/5 pooled SLAs |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `70 / 70` hidden checks passed, verifier runtime **`51.726 s`** (total Harbor job `1m 18s`), peak combined RSS **`1040.66 MiB`** (`<= 3072 MiB`), `verifier.timeout_sec = 600.0 s` (**11.6×** oracle verify time, well above `>= 4×`), `0 / 3,456` clinical gain guard violations (effective gain range `[0.9299, 1.1104]`), `max_proposal_norm = 1.2104 <= 2.0`, `probe_replay_max_diff = 0.0 <= 1e-12`.
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `2 / 3` checks passed (source integrity passes, unimplemented hooks fail cleanly), verifier runtime **`2.157 s`** (total Harbor job `26 s`).

### Pooled Oracle Headroom Table
| Metric | Oracle Pooled | Ceiling | Headroom |
|---|---:|---:|---:|
| Gain | `0.007594` | `0.010200` | **25.55%** |
| Light | `0.064271` | `0.082000` | **21.62%** |
| Motion | `0.058984` | `0.077000` | **23.40%** |
| Noise | `0.184284` | `0.279000` | **33.95%** |
| Spectrum | `0.020397` | `0.029700` | **31.32%** |

### Per-Regime Oracle Performance Table
Ceilings: `GainAdj <= 0.058`, `Light <= 0.103`, `Motion <= 0.092`, `Noise <= 0.388`, `Spectrum <= 0.039`. Tightest of all 60 per-regime checks: `R09_band_edge_low_hr:light` (`0.07832 <= 0.103`, **23.96% headroom**). Every continuous SLA has `>= 21.6%` fair oracle headroom.

| Regime | Gain | GainAdj | Light | Motion | Noise | Spectrum |
|---|---:|---:|---:|---:|---:|---:|
| `R01_single_setup_drift` | 0.0083 | 0.0304 | 0.0729 | 0.0674 | 0.1915 | 0.0213 |
| `R02_abrupt_return_2setups` | 0.0072 | 0.0285 | 0.0589 | 0.0570 | 0.1844 | 0.0195 |
| `R03_three_setups_cycling` | 0.0079 | 0.0299 | 0.0605 | 0.0525 | 0.1906 | 0.0195 |
| `R04_silent_light_dropout` | 0.0060 | 0.0272 | 0.0736 | 0.0535 | 0.1834 | 0.0210 |
| `R05_silent_motion_dropout` | 0.0070 | 0.0302 | 0.0615 | 0.0644 | 0.2006 | 0.0228 |
| `R06_heavy_local_tracking` | 0.0067 | 0.0295 | 0.0654 | 0.0636 | 0.1976 | 0.0221 |
| `R07_dense_preview_tile_errors` | 0.0065 | 0.0302 | 0.0600 | 0.0585 | 0.2058 | 0.0210 |
| `R08_correlated_hetero_noise` | 0.0052 | 0.0225 | 0.0618 | 0.0607 | 0.1493 | 0.0169 |
| `R09_band_edge_low_hr` | 0.0139 | 0.0352 | 0.0783 | 0.0669 | 0.1844 | 0.0256 |
| `R10_band_edge_high_hr` | 0.0068 | 0.0283 | 0.0526 | 0.0498 | 0.1864 | 0.0171 |
| `R11_heterogeneous_camera_optics` | 0.0075 | 0.0279 | 0.0598 | 0.0519 | 0.1766 | 0.0188 |
| `R12_combined_nonstationary_stress` | 0.0081 | 0.0266 | 0.0659 | 0.0616 | 0.1608 | 0.0194 |

## 5. Verdict
`ready_for_c` — All blind verification, authenticity, anonymity, discrimination (6/6 wrong controls including Round 1 strong competent baseline and archived Round 0 winner failing `0.0`), Harbor double-baseline (`oracle=1.0`, `nop=0.0`, `0` exceptions), runtime (`11.6×` timeout headroom), memory (`1040.7 / 3072 MiB`), and continuous SLA headroom (`>= 21.6%` across all 65 checks) requirements are satisfied.
