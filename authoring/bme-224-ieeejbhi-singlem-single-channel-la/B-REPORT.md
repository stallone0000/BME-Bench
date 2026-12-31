# BME-Bench v1.0 — Role B Independent Verification Report (Round 2)

- **Task ID**: `bme-224-ieeejbhi-singlem-single-channel-la`
- **Theme / Stack**: `T01_BSP` / `neuro-signal`
- **Base Image**: `bmebench-base-neuro-signal:arm64` (default `root` user preserved, NVIDIA GB10 GPU template intact)
- **Status**: `ready_for_c`

---

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity Audit

1. **Strict Blindness**: All hidden verifier components (`tests/workload.py`, `tests/candidate_driver.py`, `tests/verify.py`, `tests/test.sh`) were designed, implemented, and frozen strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/` or prior Round 1 tests.
2. **SHA-256 & Day-1 Anonymity Audit**:
   - All 10 public files matched `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
   - Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
   - `environment/weights.bin` (13,086,916 bytes) is a clean raw float32 weight dump with no embedded pickle/archive metadata.
   - `environment/LICENSE` retains only the required MIT organizational copyright notice.
3. **Real-BME-Systems Authenticity & Contract Audit**:
   - Authentic coupled biomedical systems problem running on a real frozen upstream CUDA single-channel EEG foundation encoder (`EEGEncoder`: `BandFeat` CNN + `SlidingWindow` + 4-layer `Embedding` Transformer + 12-layer `TransformerEncoder` + `DimRedLayer`).
   - Couples unmarked cascaded digital front-end acquisition faults (0–6 disjoint quantized register offset runs of 1–24 samples in `{±16, ±32, ±48}` µV with ≥28-sample zero guards + 4-page interleaved sample lane complementary gain errors `g[p] ∈ {−2/16, −1/16, 0, +1/16, +2/16}` including cross-page offset runs and lane swaps) with 164-sparse orthonormal DCT-II telemetry coding (`int16/128`, `|y| ≤ 100` µV) simultaneously preserving physical waveform (`W`), 13–50 Hz band (`H`), 0–13 Hz band (`L`), local 32-sample transient morphology (`T`), and worst-polarity (`±1`) neural representations across two 375 ms-shifted client grids (`R0`, `R48`) within a `[2B, 448B]` forward-view budget.
   - `CONTRACT.md` has zero contradictions, ambiguities, or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

| File | Responsibility |
|---|---|
| `tests/test.sh` | Entrypoint (`chmod +x`): sets 2-thread BLAS/OMP/Torch limits and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `trap cleanup EXIT`, invokes `verify.py`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |
| `tests/workload.py` | Deterministic (`WORKLOAD_SEED = 2026123102`) hidden workload generator: 7-row receiver+VJP probe, `B=1` near-bound faulted edge trace, `B=4` fault-free permutation pair (low-amplitude, near-bound, sharp spike-wave, rhythmic), and 384 quality traces across 6 acquisition regimes × 2 recording conditions (32 traces/condition, split 16+16 into two independently shuffled `B=192` batches) with nominal 0.5–50 Hz 4th-order zero-phase Butterworth conditioning (with edge transients), 0.035 µV readout noise, and regime-specific cascaded digital faults (`a[i]`, `g[p]`, cross-page runs, lane swaps, and 10–15% fault-free rows). |
| `tests/candidate_driver.py` | Isolated candidate subprocess (480 s timeout) executing with `seed=0`, deterministic algorithms, default PyTorch float32 precision, 2 CPU threads, forward pre-hooks on `ad.model`, `ad.model.cnn`, `ad.model.TransformerEncoder`, `EEGEncoder.receive` row accounting, anti-copy/anti-second-encoder guards, bit-exact weight/mode/precision invariance checks, input non-mutation checks, peak RSS (`ru_maxrss ≤ 3 GiB`) and peak CUDA reserved memory (`≤ 2 GiB`). |
| `tests/verify.py` | Workspace SHA-256 & immutable prefix verification (`model.py` first 12,357 bytes, `adapter.py` first 2,737 bytes, no extra code/weight files), tamper-proof reference `EEGEncoder` built strictly from the verified immutable prefix + `weights.bin`, exact float64 physical metrics (`W, H, L, T`) and worst-polarity dual-grid reference CUDA features (`R0, R48`), binary reward (`1.0` iff 62/62 checks pass). |

### Hidden Verification Families (11 Families, 62 Mandatory Checks)

1. `workspace_integrity` (1 check): read-only file SHA-256, immutable prefix byte-for-byte match, no extra modules/weights.
2. `receiver_probe_and_vjp` (3 checks): 7-row CUDA forward match & VJP match (`≤ 2e-5 + 1e-4·|ref|`), `≥ 14` views with exact CNN/Transformer hook counts.
3. `execution_hooks_and_resources` (10 checks): subprocess completion, RSS ≤ 3 GiB, CUDA reserved ≤ 2 GiB, time ≤ 480 s, zero tamper/copy/precision/weight violations, and per-call hook + view-budget compliance (`receive_rows ≥ B`, `2B ≤ views ≤ 448B`, `cnn_tokens == 4·views`, `tx_views == views`) across all 5 `pack` calls (`B = 1, 4, 4, 192, 192`).
4. `interface_wire_and_permutation` (4 checks): wire format (`int16`, `nnz ≤ 164`, finite, `|y| ≤ 100` µV) on `B=1`, `B=4` order A, `B=4` order B, plus order invariance `|a−b|/max(a,b,0.05) ≤ 0.15` on all 6 metrics.
5. `quality_pooled` (8 checks): wire format on both 192-row quality batches + 6 pooled limits over all 384 traces.
6. `regime_rhythms` (6 checks): Alpha waxing & sensorimotor mu/beta (64 traces).
7. `regime_sleep` (6 checks): Sleep spindles & slow waves (64 traces).
8. `regime_fast` (6 checks): Phase-amplitude coupling & broadband fast activity (64 traces).
9. `regime_evoked` (6 checks): Evoked ERP responses & sharp spike-wave complexes (64 traces).
10. `regime_switch_blink` (6 checks): Stimulus switches & ocular blinks (64 traces).
11. `regime_muscle_contact` (6 checks): Residual EMG muscle bursts & electrode contact pops (64 traces).

---

## 3. Wrong-Control Discrimination Matrix (7 Independent Controls)

All controls were stored privately in `authoring/bme-224-ieeejbhi-singlem-single-channel-la/b-controls/r2/` and executed against the final frozen `tests/` suite. Every wrong control failed decisively (`reward = 0.0`):

| # | Control | Description | Reward | Pass / Total | Failed Families | Pooled Metrics (`W / H / L / T / R0 / R48`) |
|---|---|---|---:|---:|---|---|
| 1 | `01_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 1 / 6 | `execution_hooks_and_resources` | N/A (subprocess error) |
| 2 | `02_standalone_bypass` | Valid `receive`, bypasses `self.model.receive` / hooks (`0` views in `pack`), static DCT | **0.0** | 15 / 62 | `execution_hooks_and_resources` + all 7 quality families (8) | `15.38 / 4.10 / 14.69 / 46.29 / 197.27 / 200.46` |
| 3 | `03_decoupled_static` | Valid `receive`, 1 dummy `receive` call in `pack` (`≥ 2B` views), naive median despiking (no lane-gain recovery), static Low-96+Top-68 DCT | **0.0** | 20 / 62 | All 7 quality families (42/42 quality checks failed) | `14.48 / 4.23 / 13.74 / 44.00 / 184.18 / 187.91` |
| 4 | `04_r1_archived_winner` | Exact archived Round 1 winning strategy (`r1/a-controls/r1_winner`) | **0.0** | 20 / 62 | All 7 quality families (42/42 quality checks failed) | `18.81 / 6.32 / 17.69 / 54.28 / 249.22 / 253.16` |
| 5 | `05_strong_competent_pos_only` | Full 2-stage stopband lane-gain + greedy quantized offset recovery + 35-step CUDA Adam on `+1` polarity (`W+L+T+R0+R48`) | **0.0** | 24 / 62 | All 7 quality families (38/42 quality checks failed) | `3.87 / 1.45 / 3.72 / 13.97 / 62.04 / 56.59` |
| 6 | `06_strong_competent_both_signs_adam` | Same full 2-stage front-end + 45-step CUDA Adam on **both** polarities (`+y, -y`) optimizing worst-sign `max(E+, E-)` | **0.0** | 24 / 62 | All 7 quality families (38/42 quality checks failed) | `3.87 / 1.46 / 3.72 / 13.97 / 62.04 / 56.60` |
| 7 | `07_ultra_strong_dp_both_signs_adam` | 3-iteration robust stopband lane-gain + exact DP (`k≤6`, `L≤24`, gap ≥28) quantized offset solver + 45-step LR-scheduled CUDA Adam on **both** polarities (`W+L+T+R0±+R48±`) | **0.0** | 34 / 62 | All 7 quality families (28/42 quality checks failed) | `0.864 / 1.218 / 0.494 / 2.504 / 10.438 / 9.802` |

Even `07_ultra_strong_dp_both_signs_adam` — a strong, bug-free full pipeline using exact DP + stopband lane-gain estimation and 45-step dual-polarity CUDA Adam — failed all 7 quality families (`28/62` failed checks, including failing `L, R0, R48` on clean `regime_rhythms` and `R0, R48` on `regime_sleep`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`nop`**: `reward = 0.0`, **0 exceptions**, total Harbor runtime `25 s` (`pass=1/6, fail=5/6`).
- **`oracle`**: `reward = 1.0`, **0 exceptions**, total Harbor runtime `104 s` (`pass=62/62, fail=0/62`).
  - Verifier elapsed time: **`76.875 s`** (candidate subprocess `69.519 s`, `7.8×` margin under `verifier.timeout_sec = 600.0 s`).
  - Peak RSS: **`2.2625 GiB`** (`≤ 3.0 GiB`).
  - Peak CUDA reserved memory: **`1.4551 GiB`** (`≤ 2.0 GiB`).
  - Views per row: `392.0` (`∈ [2, 448]`), exact CNN (`4×`) and Transformer (`1×`) hook match on all calls.
  - Receiver probe max tolerance ratio: forward `0.1465`, VJP `0.0034` (`≤ 1.0`).
  - Permutation stability (`B=4` order A vs B): `0.000000` relative difference across all 6 metrics (`≤ 0.15`).

### Oracle Metrics & Headroom Across All 7 Scopes × 6 Axes (42 Continuous SLAs)

Minimum oracle headroom across all 42 continuous metrics is **`15.93%`** (`regime_fast_L`), with pooled binding axes squarely in **`18.94%–25.07%`**:

| Scope | W (lim / hr%) | H (lim / hr%) | L (lim / hr%) | T (lim / hr%) | R0 (lim / hr%) | R48 (lim / hr%) |
|---|---:|---:|---:|---:|---:|---:|
| **All traces (384)** | 0.48215 (0.61396 / **21.47%**) | 1.09862 (1.35948 / **19.19%**) | 0.08392 (0.11200 / **25.07%**) | 1.47832 (1.82374 / **18.94%**) | 0.08004 (0.10288 / **22.20%**) | 0.07970 (0.10191 / **21.80%**) |
| **Rhythms (64)** | 0.42936 (0.60955 / 29.56%) | 1.07596 (1.37807 / 21.92%) | 0.07855 (0.11032 / 28.80%) | 1.43203 (1.83902 / 22.13%) | 0.07679 (0.10356 / 25.85%) | 0.07741 (0.10396 / 25.54%) |
| **Sleep (64)** | 0.44405 (0.58617 / 24.25%) | 1.08143 (1.36006 / 20.49%) | 0.07604 (0.11088 / 31.42%) | 1.43710 (1.87330 / 23.29%) | 0.07271 (0.09877 / 26.38%) | 0.07103 (0.09828 / 27.72%) |
| **Fast activity (64)** | 0.59773 (0.72369 / 17.41%) | 1.15328 (1.43239 / 19.49%) | 0.10178 (0.12106 / **15.93%**) | 1.55833 (1.91339 / 18.56%) | 0.09694 (0.11864 / 18.29%) | 0.09769 (0.11718 / 16.63%) |
| **Evoked & spike-wave (64)** | 0.42488 (0.56002 / 24.13%) | 1.07570 (1.36029 / 20.92%) | 0.07637 (0.10500 / 27.27%) | 1.44475 (1.80766 / 20.08%) | 0.07140 (0.09671 / 26.17%) | 0.07226 (0.09562 / 24.43%) |
| **Switches & blinks (64)** | 0.45669 (0.60635 / 24.68%) | 1.08771 (1.37734 / 21.03%) | 0.08311 (0.11880 / 30.04%) | 1.46001 (1.85026 / 21.09%) | 0.07928 (0.10678 / 25.76%) | 0.07857 (0.10463 / 24.91%) |
| **Muscle & contact (64)** | 0.51663 (0.65297 / 20.88%) | 1.11547 (1.40026 / 20.34%) | 0.08487 (0.11666 / 27.25%) | 1.53271 (1.86209 / 17.69%) | 0.08046 (0.10275 / 21.70%) | 0.07831 (0.10177 / 23.05%) |

---

## 5. Hygiene Confirmation

- Temporary verify image `bmebench-b-bme-224-ieeejbhi-singlem-single-channel-la:verify` removed; zero orphaned containers running.
- All wrong-control artifacts reside strictly under `authoring/bme-224-ieeejbhi-singlem-single-channel-la/b-controls/r2/` and never inside `tasks/`.
- Ready for Role C audit (`ready_for_c`).
