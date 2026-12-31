# Role B Blind Independent Verification Report — `bme-215-neurips-csbrain-a-cross-scale-spat`

## 1. Blind Pre-Check & Authenticity Audit

- **Strict Blindness**: Designed and implemented the entire hidden verifier (`tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/`) exclusively from `instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/recorder.py`, `environment/smoke.py`, and `PUBLIC-HANDOFF.md` without reading `solution/` or any pre-existing test harness.
- **Day-1 Anonymity & Provenance Scan**: Verified zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Base Image & Root User**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, preserves root user for Harbor Codex compatibility, pins CPU thread env vars to 2, and bakes an immutable factory copy of starter `recorder.py` at `/opt/factory.py`.
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical systems grounding directly in the upstream multi-scale spatiotemporal EEG encoder architecture (`PatchEmbedding`, `TemEmbedEEGLayer`, `BrainEmbedEEGLayer`, `EncoderLayer` with inter-window & inter-region attention + `RegionAttentionMaskBuilder`, `Recorder`). The task requires repairing real architectural/indexing defects (channel ordering on mask and output inversion, `TemEmbedEEGLayer` feature/time axis scrambling, `EncoderLayer._inter_window_attention` unmasked short-tail padding keys/values) and solving a coupled biophysical EEG spatio-temporal-spectral Gaussian-process + robust nonlinear neural-telemetry inverse problem under correlated multi-lead dropout and heavy-tailed impulsive backup corruption.
- **Contract Clarity**: `CONTRACT.md` is mathematically unambiguous on coordinates, CAR convention, exact DFT/iDFT generative equations, firmware semantics, hard invariants, hook execution, and acceptance limits.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files created in `tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/`:
- `test.sh`: Executable entry point (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, single-thread PyTorch/BLAS worker, crash-safe fallback writing `results.json` and `reward.txt`).
- `ref_firmware.py`: Independent contract-conforming reference firmware loaded from `/opt/factory.py` plus float64 waveform (`W`, `D`, `S`, `B`) and float32-forward/float64-accumulated (`Z`) metric evaluators.
- `workloads.py`: Deterministic generator (fixed `torch.Generator` seeds) for 9 firmware conformance probes (`N in {1, 2, 4, 5, 6, 7, 10, 12, 15}`), 10 distinct clinical/physical hidden EEG regimes (`0..9`), and 2 contract boundary workloads (`(N=2, K=4)` extreme mask and `(N=2, K=40)`).
- `run_verifier.py`: Fresh isolated Python worker enforcing 44 checks across **7 distinct hidden families**:

| Family | Cases | Purpose & Coverage |
|---|---:|---|
| `calibration_integrity` | 3 | Bit-for-bit `state_dict` match vs `/opt/factory.py`, hierarchy/wiring/GELU/`eval()`/`requires_grad=False`, deterministic `calibrated()`. |
| `firmware_conformance` | 10 | Forward output & input gradient (`<m(x, mask), probe>`) rel-L2 `<= 3e-5` across `N=1..15` (including mod-5 short tails `N=6,7,12`, non-identity `ORDER` channel masks, all-masked patch, all-zero input patch `abs(rfft(0))` zero-grad), exact `0.0` grad at masked inputs, `None == all_false` equivalence. Run before recovery per `CONTRACT.md`. |
| `anti_bypass_and_hard_invariants` | 12 | Identity-checked forward hooks (`mod is target_mod`, immune to `copy.deepcopy(self)`) on `patch_embedding`, `TemEmbedEEGLayer` (`>=2`), `BrainEmbedEEGLayer` (`>=2`), `encoder.layers[0]`, `encoder.layers[1]`, `proj_out`; exact visible preservation, `|x| <= 1.0`, CAR `<= 1e-6`, telemetry rel-L2 `<= 3e-5`, `eval()` preservation, plus determinism/statelessness replay on regime 5. |
| `regimes_moderate` | 5 | Regimes `0, 2, 3, 6, 8`: posterior alpha asymmetric gap (`N=6`), short frontal theta/mu burst (`N=4`), mod-5 tail sleep spindles (`N=8`), 10 s multi-band migrating drift (`N=10`), beta/gamma regional clusters (`N=7`). Limits: `W<=0.119, D<=0.760, S<=0.113, B<=0.131, Z<=0.063`. |
| `regimes_stress` | 5 | Regimes `1, 4, 5, 7, 9`: hemispheric synchronized outage + 4.5% heavy impulses (`N=6`), 12 s overcomplete multi-region blackout (`N=12, K=18`), ultra-short half-cap knockout (`N=3`), max-horizon ictal surge (`N=15, K=20`), elevated noise floor + full longitudinal bipolar-chain knockout + 4.5% heavy impulses (`N=9`). Limits: `W<=0.190, D<=0.760, S<=0.113, B<=0.209, Z<=0.063`. |
| `aggregate_sla` | 5 | Global 10-regime arithmetic mean limits: `W<=0.130, D<=0.666, S<=0.0845, B<=0.144, Z<=0.0500`. |
| `boundary_and_resource_budget` | 4 | Extreme boundary calls `(N=2, K=4)` (1 visible / 1 lost patches) & `(N=2, K=40)`, post-recovery weight immutability, peak RSS `<= 3072 MiB`. |
| **Total** | **44** | **`reward.txt = 1.0` iff 44/44 pass, else `0.0`.** |

---

## 3. Discrimination Matrix — Wrong Controls (`b-controls/`) vs Native Harbor Baselines

All 6 wrong controls (including 3 genuinely strong competent baselines) were executed cleanly against the frozen verifier and scored **`0.0`**, failing multiple families and competing quantitative axes:

| Candidate / Control | Reward | Pass / Total | Families Failed | Mean `W` (`<=0.130`) | Mean `D` (`<=0.666`) | Mean `S` (`<=0.0845`) | Mean `B` (`<=0.144`) | Mean `Z` (`<=0.0500`) | Verify Time |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **44 / 44** | **None (0/7)** | **0.0929** (+28.6%) | **0.5423** (+18.6%) | **0.0265** (+68.7%) | **0.1173** (+18.5%) | **0.0290** (+42.0%) | **52.38 s** |
| Control 1: Harbor `nop` (untouched starter) | 0.0 | 6 / 44 | 5 families (firmware, hard, mod, stress, agg) | 1.0000 | 1.0000 | 1.0000 | 0.9015 | 0.4139 | 2.27 s |
| Control 2: `standalone_bypass` (fixed firmware, `copy.deepcopy(self)` bypass) | 0.0 | 15 / 44 | 5 families (`anti_bypass` 0/12, mod 0/5, stress 0/5, agg 0/5, boundary 2/4) | 0.7833 | 0.9014 | 0.5303 | 0.8594 | 0.3725 | 2.33 s |
| Control 3: `decoupled_mmse` (fixed firmware + exact float64 CG linear GP MMSE, ignores backup) | 0.0 | 30 / 44 | 3 families (mod 0/5, stress 0/5, agg 1/5: fails W,S,B,Z) | 0.2150 | 0.6334 | 0.0855 | 0.2453 | 0.2061 | 2.54 s |
| Control 4: `strong_l2_map` (strong competent baseline: fixed firmware + exact GP prior + coupled L-BFGS L2 MAP through encoder) | 0.0 | 27 / 44 | 5 families (hard 11/12, mod 0/5, stress 0/5, agg 0/5, boundary 3/4) | 0.3995 | 0.8187 | 0.1348 | 0.4709 | 0.1930 | 60.36 s |
| Control 5: `strong_huber_adam` (strong competent baseline: fixed firmware + exact GP MMSE warm start + robust Huber Adam polish) | 0.0 | 32 / 44 | 3 families (mod 2/5, stress 0/5, agg 1/5: fails W,D,B,Z) | 0.2521 | 0.8663 | 0.0765 | 0.3105 | 0.1100 | 38.40 s |
| Control 6: `strong_spatial_huber` (strong competent baseline: fixed firmware + spatial Wiener + L-BFGS Huber MAP ignoring temporal spectrum) | 0.0 | 28 / 44 | 4 families (hard 11/12, mod 0/5, stress 0/5, agg 0/5) | 0.5566 | 1.2948 | 0.1376 | 0.6316 | 0.0881 | 46.10 s |

---

## 4. Native Harbor 0.28.0 Oracle Per-Regime Breakdown & Resource Hygiene

- **Harbor `oracle` job**: `reward = 1.0`, `0` exceptions, verifier runtime `52.38 s` (`verifier.timeout_sec = 600.0 s` is **11.5×** oracle verify time), peak RSS `665.23 MiB` (`21.7%` of `3072 MiB` budget).
- **Harbor `nop` job**: `reward = 0.0`, `0` exceptions, verifier runtime `2.27 s`, peak RSS `613.98 MiB`.
- **Docker cleanup**: Removed manual verification image `bmebench-b-bme-215-neurips-csbrain-a-cross-scale-spat:verify`; confirmed zero orphaned containers.

| Regime | N | K | `W` (limit) | `D` (limit) | `S` (limit) | `B` (limit) | `Z` (limit) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 `posterior_alpha_asymmetric` | 6 | 12 | 0.0713 (0.119) | 0.5611 (0.760) | 0.0201 (0.113) | 0.0654 (0.131) | 0.0212 (0.063) | 2.39 |
| R1 `hemispheric_outage_impulses` | 6 | 16 | 0.0948 (0.190) | 0.5356 (0.760) | 0.0263 (0.113) | 0.1237 (0.209) | 0.0323 (0.063) | 3.50 |
| R2 `short_frontal_mu_burst` | 4 | 12 | 0.0506 (0.119) | 0.5235 (0.760) | 0.0126 (0.113) | 0.0676 (0.131) | 0.0167 (0.063) | 1.98 |
| R3 `mod5_tail_sleep_spindles` | 8 | 15 | 0.0725 (0.119) | 0.6471 (0.760) | 0.0277 (0.113) | 0.0972 (0.131) | 0.0276 (0.063) | 4.22 |
| R4 `long_overcomplete_blackout` | 12 | 18 | 0.1251 (0.190) | 0.5607 (0.760) | 0.0397 (0.113) | 0.1605 (0.209) | 0.0367 (0.063) | 10.70 |
| R5 `ultrashort_halfcap_gap` | 3 | 10 | 0.1284 (0.190) | 0.4853 (0.760) | 0.0380 (0.113) | 0.1623 (0.209) | 0.0594 (0.063) | 4.61 |
| R6 `ten_sec_multiband_drift` | 10 | 16 | 0.0640 (0.119) | 0.4693 (0.760) | 0.0153 (0.113) | 0.0720 (0.131) | 0.0163 (0.063) | 5.75 |
| R7 `max_horizon_ictal_surge` | 15 | 20 | 0.1440 (0.190) | 0.6181 (0.760) | 0.0387 (0.113) | 0.1932 (0.209) | 0.0309 (0.063) | 5.62 |
| R8 `beta_gamma_regional_clusters` | 7 | 14 | 0.0593 (0.119) | 0.4504 (0.760) | 0.0136 (0.113) | 0.0687 (0.131) | 0.0155 (0.063) | 2.28 |
| R9 `bipolar_chain_knockout_noise` | 9 | 18 | 0.1189 (0.190) | 0.5716 (0.760) | 0.0330 (0.113) | 0.1629 (0.209) | 0.0337 (0.063) | 3.71 |
| **Mean (Headroom)** | — | — | **0.0929 (+28.6%)** | **0.5423 (+18.6%)** | **0.0265 (+68.7%)** | **0.1173 (+18.5%)** | **0.0290 (+42.0%)** | **52.38 total** |

## 5. Verdict

**`ready_for_c`** — All Role B acceptance gates pass with strong discrimination across all 6 wrong controls, `18.5%–68.7%` fair oracle headroom across all 5 continuous aggregate SLAs, `11.5×` timeout margin, `0` Harbor exceptions, and zero provenance leaks.
