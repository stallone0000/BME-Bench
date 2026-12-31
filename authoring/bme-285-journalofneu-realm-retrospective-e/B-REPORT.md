# Role B Independent Verification Report — `bme-285-journalofneu-realm-retrospective-e`

## 1. Pre-Check: Blind Independence, Anonymity & Real-BME-Systems Authenticity

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, and `environment/**` (including `CONTRACT.md`, `Dockerfile`, `smoke.py`, `core/*.py`, and `student.f32`). Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames/hostnames, shared paths, or mirror URLs present.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1`, and contains no archives or symlinks.
- **Real-BME-Systems Authenticity**: Verified authentic upstream neural-interface architecture — the real 10-layer causal distilled Mamba-2 `Encoder` (`core/layers.py`, `core/encoder.py`) with 19 MiB frozen pretrained weights (`student.f32`), upstream `past_context` / `r2_axes` (`core/probe.py`), and a coupled two-stage causal streaming cortical field recovery (`Recovery`) and planar motor velocity decoding (`Readout`) problem under non-stationary 96-contact (12 × 8-bank) array degradation.
- **Contract Consistency**: Verified `CONTRACT.md` specifies exact tensor shapes, float64 IPC, bounds (`[-6, 6]` / `[-5, 5]`), preprocessing (CAR + per-contact population-std scaling; per-axis velocity scaling without centering), exact unrounded inclusive caps, and zero undocumented tie-breaks or traps.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-285-journalofneu-realm-retrospective-e/tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh` (no separate `tests/Dockerfile`).

- `tests/test.sh`: Creates `/logs/verifier`, uses a `mktemp -d` scratch directory cleaned via `trap cleanup EXIT`, caps all CPU BLAS/PyTorch thread pools at 2 (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`), runs `grader.py`, and guarantees valid `results.json` and `reward.txt` even on candidate crash.
- `tests/worker.py`: Isolated subprocess worker (one process for Stage 1 `Recovery`, one process for Stage 2 `Readout`) communicating strictly over dedicated binary `os.pipe()` file descriptors (`pass_fds`), keeping candidate `stdout` monitored separately (any output fails silence check) and keeping hidden test ground truth and future ticks strictly inside the parent evaluator process.
- `tests/grader.py`:
  - Verifies exact SHA-256 of immutable files (`core/__init__.py`, `core/layers.py`, `student.f32`), exact immutable prefixes up to `# EDIT BELOW\n` in `core/encoder.py` and `core/probe.py`, and that both starter suffixes changed.
  - Compiles an isolated pristine copy of `Encoder` and `r2_axes` strictly from the verified immutable prefixes (immune to candidate monkey-patching below `# EDIT BELOW`).
  - Streams tick-by-tick (`t = 0..499`) enforcing real floating dtype, exact shapes `(6, 96)` / `(6, 2)`, finiteness, and bounds `[-6, 6]` / `[-5, 5]` on every frame before advancing.
  - Evaluates all 6 contract metrics (`missing_error`, `live_error`, `feature_loss` via pristine `Encoder.load().embed` on 2 uniformly chosen test windows per session, `motor_error` via pristine `r2_axes`, `slow_error` on `||V|| <= 0.75`, `change_error` on frame-to-frame error increments) across 12 hidden sessions and monitors total peak RSS across parent + both worker processes (`<= 3072 MiB`).
- `tests/phantom.py`: Independent deterministic 12-session multi-regime generator (6 distinct adversarial regimes × 2 sessions) combining balanced curved/two-phase reaches with exact holds, distributed lead/lag/simultaneous directional fields, speed modulation, slow shared cortical states, oscillatory bursts, local neural variability, exact CAR + calibration scaling, and all 8 contract fault mechanisms.

### Hidden Test Families (`99` total checks across `9` families)

| Family | Checks | Scope |
|---|---:|---|
| `F0_integrity_and_antibypass` | 5 | Immutable SHA-256 digests, exact `# EDIT BELOW` prefixes, both starter suffixes changed, isolated workers + zero stdout, sign-flip input-sensitivity anti-bypass |
| `F1_causality_determinism_and_edges` | 3 | Strict zero-lookahead causality (bit-exact prefix `t=0..149` under divergent future `t=150..219`), strict repeat determinism, extreme boundary stability (95/96 NaNs leaving 1 finite contact, `±80` transients, zero-flatline contacts) |
| `F2_regime1_bank_outage_and_disturbances` | 14 | Sessions 0–1: bank-aligned NaN outages + heavy bank polarization transients + long/curved reaches |
| `F3_regime2_gain_and_offset_drift` | 14 | Sessions 2–3: strong time-varying contact gain (`±56%`) and polarization offset drift |
| `F4_regime3_common_ref_and_transients` | 14 | Sessions 4–5: severe common-reference pickup + sharp multi-contact impulsive transients + fast reaches |
| `F5_regime4_stuck_contacts_and_noise` | 14 | Sessions 6–7: frequent unmarked stuck/flatlined contacts + elevated noise bursts + oscillatory bursts |
| `F6_regime5_nonstationary_rolling` | 14 | Sessions 8–9: non-stationary rolling contiguous dropouts, switching faults, curved/reversal reaches |
| `F7_regime6_compound_adversarial` | 14 | Sessions 10–11: compound multi-fault cocktail across all 8 fault types + curved reaches and holds |
| `F8_pooled_sla_and_resources` | 7 | All 6 pooled 12-session SLA caps + total peak working memory `<= 3072 MiB` |

## 3. Wrong-Control Discrimination Matrix (5 Independent Controls)

All control scripts are stored privately under `authoring/bme-285-journalofneu-realm-retrospective-e/b-controls/` and executed inside Docker (`--rm --cpus=2`, thread caps = 2) against the frozen `/tests/test.sh`:

| Control | Reward | Pass / Total | Pooled Missing (`<=0.320`) | Pooled Live (`<=0.285`) | Pooled Feature (`<=0.0133`) | Pooled Motor (`<=0.238`) | Pooled Slow (`<=0.1225`) | Pooled Change (`<=0.0280`) | Failed Hidden Families |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. `nop` (untouched starter) | **0.0** | 20 / 99 | 1.01301 (F) | 1.12464 (F) | 0.19645 (F) | 1.00142 (F) | 0.16021 (F) | 0.08654 (F) | F0, F2–F8 (8/9) |
| 2. `standalone_bypass` (external script + stub suffixes) | **0.0** | 21 / 99 | 1.01301 (F) | 1.01297 (F) | 0.31710 (F) | 1.00220 (F) | 0.16501 (F) | 0.08654 (F) | F0, F2–F8 (8/9) |
| 3. `decoupled_static` (median-CAR + 0-fill + k=0 Ridge) | **0.0** | 21 / 99 | 1.01301 (F) | 1.01049 (F) | 0.14379 (F) | 0.44123 (F) | 0.35385 (F) | 0.20067 (F) | F2–F8 (7/9) |
| 4. `strong_competent_baseline` (2-iter Huber-CAR + PCA + 14-lag Ridge + EMA) | **0.0** | 24 / 99 | 0.44703 (F) | 0.40828 (F) | 0.02915 (F) | 0.30035 (F) | 0.25963 (F) | 0.03879 (F) | F2–F8 (7/9; all 6 pooled caps failed) |
| 5. `ultra_strong_baseline` (3-lag AR + stuck/NaN filter + 5-iter Huber `[z,cm]` + 11-lag Ridge) | **0.0** | 81 / 99 | 0.31083 (P) | 0.28170 (P) | 0.01336 (F) | 0.21711 (P) | 0.18411 (F) | 0.03298 (F) | F2–F8 (7/9; 3 pooled caps failed) |

Note on blind calibration: An initial blind draft of `phantom.py` injected synthetic static per-contact DC offsets up to `±2.5 SD` (and sustained 3-bank `±2.2 SD` shifts) which saturated realistic intracortical offset tracking (`±0.48 SD`); recalibrating our independent 6-regime generator to realistic intracortical gain/offset/bank polarization scales preserved complete discrimination against all 5 wrong controls (including both strong classical baselines failing all 6 regimes) while giving fair `16.1%–22.8%` pooled headroom to the upstream oracle.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` and `nop`)

Executed via `harbor run -e docker` with proxies unset:
- **Oracle** (`bme-285-journalofneu-realm-retrospective-e-oracle`): `reward.txt = 1.0`, `99 / 99` checks passed, `0` Harbor exceptions, verifier elapsed = **`38.12 s`** (`timeout_sec = 600.0 s` → **`15.7×`** headroom), total peak RSS = **`1810.84 MiB` (`1.77 GiB <= 3.0 GiB`)**.
- **NOP** (`bme-285-journalofneu-realm-retrospective-e-nop`): `reward.txt = 0.0`, `20 / 99` checks passed (`79` failed), `0` Harbor exceptions, verifier elapsed = **`20.94 s`**, total peak RSS = **`1802.41 MiB`**.

### Oracle Headroom Table (Native Harbor 0.28.0)

| Metric | Pooled Value | Pooled Cap | Pooled Headroom | Max Session Value | Session Cap | Session Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Missing error | 0.265648 | 0.320000 | **+16.99%** | 0.278520 | 0.350000 | **+20.42%** |
| Live error | 0.232948 | 0.285000 | **+18.26%** | 0.242808 | 0.313000 | **+22.43%** |
| Feature loss | 0.010694 | 0.013300 | **+19.59%** | 0.014029 | 0.017900 | **+21.63%** |
| Motor error | 0.183828 | 0.238000 | **+22.76%** | 0.210405 | 0.272000 | **+22.65%** |
| Slow error | 0.102760 | 0.122500 | **+16.11%** | 0.116886 | 0.151000 | **+22.59%** |
| Change error | 0.022042 | 0.028000 | **+21.28%** | 0.024175 | 0.034000 | **+28.90%** |

All 6 pooled headrooms lie strictly within the `16.1%–22.8%` sweet spot (`>= 15%`), all 6 session-max headrooms exceed `20.4%`, and temporary verification Docker image `bmebench-b-bme-285-journalofneu-realm-retrospective-e:verify` has been cleaned up. Verdict: **`ready_for_c`**.
