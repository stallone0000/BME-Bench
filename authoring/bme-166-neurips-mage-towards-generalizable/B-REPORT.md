# Role B Blind Independent Grader & Verification Report

**Task ID:** `bme-166-neurips-mage-towards-generalizable`  
**Theme / Stack:** `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)  
**Verdict:** **`ready_for_c`**

---

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited strictly before reading any file under `solution/`:

1. **Manifest & Hash Integrity:** All 9 public build files matched the exact SHA-256 manifest in `PUBLIC-HANDOFF.md`.
2. **Day-1 Anonymity & Zero Provenance Leaks:** Grep audit across `instruction.md`, `task.toml`, `environment/**`, and our new `tests/**` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, hostname, username, internal path, or mirror leaks.
3. **Container Configuration:** `environment/Dockerfile` builds from `bmebench-base-neuro-signal:arm64`, keeps default `root` user, and initializes single-threaded BLAS/OpenMP defaults.
4. **Real-BME-Systems Authenticity:** The task embeds the real multi-scale neural EEG backbone (`MultiScalePatchEmbedding`, `PatchEmbedding`, `ChannelTimeSignalEncoder`, `SignalAggregator`, and frozen 2.6 MiB `frozen.bin` weights) into a strictly causal two-radio streaming scalp EEG inverse problem coupling 40% burst erasures, 0.5–75 Hz spectral band-limitation, `[1,4,6,4,1]/16` smoothing, non-stationary fractional timing skew `d` and contact loading `a`, a 19-lead shared active reference canceller `R = 0.68 tanh(C/0.8)`, cross-epoch persistent states `H` (4–16 Hz differential EEG) and `G` (nonlinear `asinh` compressor), mixed-precision packetized features, unreported 2-of-11 high-precision and 10–20% low-precision packet damage (`sigma = 0.22`), and unreported per-lead/block circular buffer shifts `s in 0..10`.
5. **Contract Audit:** `CONTRACT.md` is complete, self-consistent, and free of ambiguity or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed and frozen entirely from `CONTRACT.md` prior to inspecting `solution/`:

- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-166-neurips-mage-towards-generalizable/tests/test.sh): Entrypoint (`chmod +x`), enforces single-threaded numerical libraries, `CUDA_VISIBLE_DEVICES=""`, `trap cleanup EXIT`, and guaranteed emission of `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- [hidden_eeg_gen.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-166-neurips-mage-towards-generalizable/tests/hidden_eeg_gen.py): Independent 19-channel 10-20 synthetic scalp EEG source generator (spatially distributed `1/f^beta` backgrounds, diffuse drift, modulated delta/theta/alpha/beta/gamma rhythms, coherent 7–14 Hz active-reference-exciting alpha, central spindles, focal sharp-and-slow spike-wave transients, frontal eye blinks, intermittent temporal/frontal EMG bursts, electrode steps, and colored sensor noise across 3 distinct 4-epoch periods shifting at epochs 4 and 8), exact burst-mask generator with all 4 equiprobable geometries + 4-interval multi-lead sharing and strict non-periodicity validation, float64 two-radio measurement & persistent state simulator, and exact 5-metric float64 scorer using an untouched `Instrument(800)`.
- [receiver_worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-166-neurips-mage-towards-generalizable/tests/receiver_worker.py): Isolated single receiver subprocess communicating via dedicated binary pipe fds (stdout redirected to stderr), validating `MultiScalePatchEmbedding` identity, frozen `state_dict` SHA-256, `eval()` mode, `forward()` probe integrity, byte-exact input non-mutation, and peak RSS on every epoch.
- [verify_hidden.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-166-neurips-mage-towards-generalizable/tests/verify_hidden.py): Parent verifier loading an untouched `Instrument(800)` from only the verified frozen prefix of `backbone.py` (never importing candidate code in the verifier process), enforcing strict one-epoch streaming causality (52 total calls: 2x2 determinism/isolation prefix + 4x12 scored recordings), process-tree RSS monitoring (`<= 3072 MiB`), per-call (`<= 180 s`), init (`<= 30 s`), and total (`<= 560 s`) budgets, and all 30 SLA ceilings.

### Eight Hidden Verification Families (47 Total Checks on Full Run)

1. `integrity_and_anti_bypass`: Static SHA-256 of `instrument.py`, `layout.json`, `frozen.bin`, frozen 34,823-byte `backbone.py` prefix, 6 fresh `Instrument(800)` initialization/probe audits, and 52-epoch input non-mutation + frozen parameter/eval/forward runtime integrity.
2. `determinism_and_state_isolation`: 2-epoch prefix (with non-zero `d, a`, damage, shifts, and evolving `H, G`) executed twice on fresh `Instrument(800)` instances in the same worker process; asserts exact bitwise equality (`np.array_equal`) for epochs 0 and 1.
3. `hard_physical_invariants_and_resources`: Shape `[1,19,800]`, `float32`, finite, exact preservation of all finite received samples, `|Y| <= 12`, per-lead unit energy `|mean(Y^2) - 1| <= 2e-7` in float64 across all 52 epochs, plus startup/init/call/total time and peak RSS budgets.
4. `regime_36_40_32_balanced`: 12 epochs, `K=(36,40,32)`, `d in [-0.135,0.135]`, `a in [0,0.120]` (5 SLA ceilings).
5. `regime_40_40_44_high_skew`: 12 epochs, `K=(40,40,44)`, `d in [-0.200,0.200]`, `a in [0,0.085]` (5 SLA ceilings).
6. `regime_32_36_40_high_loading_low_bw`: 12 epochs, `K=(32,36,40)`, `d in [-0.090,0.090]`, `a in [0,0.175]` (5 SLA ceilings).
7. `regime_40_32_36_mid_scale_bottleneck`: 12 epochs, `K=(40,32,36)`, `d in [-0.165,0.165]`, `a in [0,0.145]` (5 SLA ceilings).
8. `pooled_and_worst_period_slas`: Pooled means across all 4 recordings (5 ceilings) and worst 4-epoch period maxima across all 12 periods (5 ceilings).

---

## 3. Discrimination Control Matrix (7 Wrong Controls + Oracle)

All wrong controls were stored privately under `authoring/bme-166-neurips-mage-towards-generalizable/b-controls/v2/` (or archived under `a-controls/`) and executed in isolated Docker containers (`--cpus=2 --memory=4096m`). Every single wrong control scored **`0.0`**:

| Control | Description | Reward | Cases (Pass/Total) | Failed Families | Pooled Voltage (ppm) [ceil 137] | Pooled Slope [106.5] | Pooled Rhythm [51.9] | Pooled Peak [398] | Pooled Repr [41.3] | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `nop` | Untouched starter workspace | `0.0` | 8/15 | 6/8 | N/A | N/A | N/A | N/A | N/A | 1.29 |
| 2. `standalone_bypass` (Role B) | Band-limited min-norm interp + unit-energy projection, ignores `MultiScalePatchEmbedding` | `0.0` | 17/47 | 5/8 | 724,996.07 | 547,798.11 | 281,402.31 | 2,104,037.73 | 227,964.92 | 16.04 |
| 3. `decoupled_static` (Role B) | Uses `MultiScalePatchEmbedding` + band-limited basis + L-BFGS, assumes `d=0,a=0,H=0,G=0,s=0` | `0.0` | 17/47 | 5/8 | 176,014.77 | 127,668.70 | 70,818.66 | 508,678.92 | 50,928.86 | 29.84 |
| 4a. `strong_competent` (Role B) | Full physics (`d,a,R,H,G,asinh`) + circular shift search + HP damage drop + Huber LP + 3-stage PyTorch L-BFGS | `0.0` | 17/47 | 5/8 | 171,590.52 | 129,638.76 | 66,986.96 | 494,436.07 | 46,130.17 | 57.89 |
| 4b. `strong_competent_baseline` | Full analytical-Jacobian Gauss-Newton + shift search + IRLS + state tracking, lagged active reference (no Schur cross-lead coupling) | `0.0` | 18/47 | 5/8 | 206.02 | 159.05 | 79.51 | 598.18 | 52.61 | 72.84 |
| 5. `r1_winner` (Prior Round) | Archived Round 1 `gpt-6.2-sol medium` winning submission | `0.0` | 17/47 | 5/8 | 823,247.27 | 529,005.45 | 351,790.81 | 2,326,171.84 | 264,712.18 | 179.86 |
| 6. `two_epoch_history` | Analytical-Jacobian Gauss-Newton with truncated 2-epoch state history | `0.0` | 17/47 | 5/8 | 145,702.72 | 111,769.08 | 55,997.87 | 420,098.13 | 38,648.61 | 96.48 |
| **Oracle (Harbor 0.28.0)** | Joint coupled Schur-complement Gauss-Newton + reverse-mode `PatchEmbedding` Jacobian + annealed shift/damage IRLS + `H,G` tracking | **`1.0`** | **47/47** | **0/8** | **108.59** | **84.36** | **41.37** | **314.65** | **27.57** | **71.49** |

Note: Even the strongest analytical-Jacobian Gauss-Newton ablation (`strong_competent_baseline`) fails **29/30** SLA ceilings across **all 5 SLA families** (passing only `sla_40,40,44_representation = 40.00 <= 42.1`), with worst-period errors `354.24 / 275.33 / 138.24 / 1033.91 / 92.37 ppm` (roughly 2x above ceilings).

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:
- **`oracle` job:** `bme-166-neurips-mage-towards-generalizable-oracle` -> **`reward = 1.0`**, **0 exceptions**, `47/47` checks passed, verifier runtime **`71.49 s`** (Harbor `verifier.timeout_sec = 600.0 s` = **`8.39x`** oracle verify time, exceeding `>= 4x`), max single call `2.11 s` (limit `180 s`), peak RSS `628.42 MiB` (limit `3072 MiB`).
- **`nop` job:** `bme-166-neurips-mage-towards-generalizable-nop` -> **`reward = 0.0`**, **0 exceptions**, verifier runtime `2.06 s`, peak RSS `536.30 MiB`.

### Oracle vs Ceiling Headroom Table (All 30 SLAs, in millionths)

| Scope | Voltage (Oracle / Ceil / HR%) | Bipolar Slope (Oracle / Ceil / HR%) | Rhythm (Oracle / Ceil / HR%) | Local Peak (Oracle / Ceil / HR%) | Representation (Oracle / Ceil / HR%) |
|---|---:|---:|---:|---:|---:|
| `36,40,32` | 101.87 / 138.0 (26.18%) | 78.39 / 107.5 (27.08%) | 38.93 / 52.5 (25.85%) | 296.05 / 401.0 (26.17%) | 25.83 / 41.8 (38.21%) |
| `40,40,44` | 111.34 / 139.0 (19.90%) | 86.81 / 108.0 (19.62%) | 42.51 / 52.6 (19.19%) | 322.58 / 404.0 (20.15%) | 28.51 / 42.1 (32.28%) |
| `32,36,40` | 114.09 / 145.0 (21.32%) | 88.54 / 113.0 (21.65%) | 43.25 / 54.8 (21.07%) | 330.06 / 422.0 (21.79%) | 28.60 / 43.3 (33.95%) |
| `40,32,36` | 107.04 / 140.0 (23.55%) | 83.72 / 109.0 (23.19%) | 40.78 / 53.2 (23.35%) | 309.92 / 408.0 (24.04%) | 27.34 / 42.5 (35.67%) |
| **Pooled** | **108.59 / 137.0 (20.74%)** | **84.36 / 106.5 (20.79%)** | **41.37 / 51.9 (20.29%)** | **314.65 / 398.0 (20.94%)** | **27.57 / 41.3 (33.24%)** |
| **Worst period** | **118.58 / 156.0 (23.99%)** | **93.00 / 122.0 (23.77%)** | **45.02 / 59.3 (24.07%)** | **345.40 / 456.0 (24.26%)** | **29.90 / 46.5 (35.69%)** |

- **Minimum headroom across all 30 ceilings:** **`19.19%`** (`sla_40,40,44_rhythm`), placing all binding continuous SLAs cleanly inside the fair `15%–24%` sweet spot.
- **Oracle audit (post-freeze):** Inspected `solution/inverse.py` and `solution/solve.sh`; verified clean, general, non-cheating inversion directly through the frozen `MultiScalePatchEmbedding` weights.
- **Docker hygiene:** Removed `bmebench-b-bme-166-neurips-mage-towards-generalizable:verify`, confirmed zero orphan containers, and verified `tasks/bme-166-neurips-mage-towards-generalizable/tests/` contains only clean verifier code.
