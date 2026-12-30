# Role B Independent Blind Verification Report — Round 2

- **Task ID**: `bme-166-neurips-mage-towards-generalizable` (`T07_NRE`, `neuro-signal`, CPU-only `linux/arm64`)
- **Verdict**: `ready_for_c`
- **Summary**: All public anonymity, real-BME-systems authenticity, contract clarity, determinism, isolation, anti-bypass, discrimination, runtime, memory, and fair-headroom gates pass cleanly. On our freshly designed blind independent verifier (`tasks/bme-166-neurips-mage-towards-generalizable/tests/`, 7 hidden families, 58 mandatory checks), native Harbor 0.28.0 `oracle` scores **`1.0`** (`58/58`, `56.51 s` verify time, `10.6×` timeout headroom, `569.1 MiB` peak RSS, **`+16.30%` to `+26.58%`** headroom across every continuous SLA), native Harbor `nop` scores **`0.0`** (`0` exceptions), and all **6 independent wrong controls** — including two bug-free strong competent baselines (`strong_alternating` and `strong_cauchy_irls`) and the archived Round 0 winning strategy (`r0_winner`) — fail **`0.0`** decisively across all 4 acquisition regimes and all 12 four-epoch clinical periods (`3.81×` to `1,395×` over ceiling).

---

## 1. Blind Pre-Check: Anonymity, Real-BME-Systems Authenticity & Contract Audit

Strictly before reading `solution/` or any private authoring files, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited:

- **Byte-Exact Inventory**: All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests identically.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper title, author, venue, DOI, arXiv, GitHub/mirror URL, local username, hostname, or internal path leaks across all text files and `frozen.bin`.
- **Docker Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` and retains default `root` user.
- **Real-BME-Systems Authenticity**: Confirmed genuine. The task embeds the real upstream multi-scale EEG neural backbone (`MultiScalePatchEmbedding`, 6-layer `ChannelTimeSignalEncoder`, `SignalAggregator`; 449 frozen parameter/buffer tensors in `frozen.bin` + `layout.json`) inside a coupled streaming 19-lead 10–20 scalp EEG inverse problem requiring simultaneous recovery of:
  1. 320 erased samples per lead in non-periodic 3–8 (up to 10 across 50-sample boundaries) burst masks under exact `[0.5, 75] Hz` DFT bandlimitation (`480` observed + `202` stopband constraints -> `118` free signal modes per lead),
  2. Time-varying per-lead, per-200-sample-block fractional timing skew `d` and contact loading `a` (AR(1) `0.70/0.30` drift with `0.18` per-lead reset probability and period resets at epochs 0, 4, 8),
  3. Persistent cross-epoch common-average-referenced 4–16 Hz predictor `H` (`H_next = 0.62*H + 0.19*P(X - mean_channels(X))`),
  4. Nonlinear multi-scale temporal+spectral neural feature inversion (`PatchEmbedding` scales `p = 50, 100, 200`) under 1000× heteroscedastic noise (`[5e-6, 8e-6]` vs `[0.004, 0.007]`) and an unflagged 2-of-11 high-precision packet damage budget (`sigma_dmg = 0.22`) plus `10–20%` low-precision packet damage,
  5. Exact observed-sample preservation, `|Y| <= 12`, and per-lead unit-energy conservation `|mean(Y^2) - 1| <= 2e-7`.
- **Contract Clarity**: Round 1 defects are resolved cleanly in Round 2 `CONTRACT.md` (symmetric worst-recording ceilings, stricter pooled ceilings, `1.13` worst-period ratio cap across all 12 periods, explicit burst-geometry and sampling laws, SVD rank screening in the reference solver).

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

Constructed from scratch strictly from `CONTRACT.md` using 4 files (`test.sh`, `run_verifier.py`, `worker.py`, `workload.py`):

- **Isolated Persistent Worker & Strict Zero-Lookahead**: `run_verifier.py` verifies frozen SHA-256 digests (`instrument.py`, `layout.json`, `frozen.bin`, and the exact 34,823-byte `backbone.py` prefix up to `    # Receiver extension\n`), instantiates an untouched parent reference `Instrument(800)` strictly from that verified clean prefix (never executing candidate code in the parent), and communicates with one persistent isolated `worker.py` subprocess over dedicated binary OS pipes (`stdout` redirected to `stderr`, `/tests` excluded from `sys.path`, `CUDA_VISIBLE_DEVICES=""`, single-threaded BLAS/OpenMP/PyTorch). Each epoch is materialized and sent strictly causally only after the previous epoch commits and is copied and validated.
- **Clinical Scalp EEG Hidden Workload (`workload.py`)**: Independent 19-lead 10–20 scalp topography generator with physically grounded `1/f^beta` cortical dipole background + common diffuse slow drift, waxing/waning physiological rhythms (delta, theta, posterior alpha, central sleep spindles, frontocentral beta, focal low-gamma) evaluated on continuous recording time `(800e+t)/200`, clinical transients (asymmetric focal epileptiform spikes/sharp waves + after-going slow waves, K-complexes), artifacts (frontal ocular blinks, focal temporal/frontal 24–62.5 Hz EMG bursts, single-lead electrode pops), mild colored sensor noise, and 12 distinct clinical period profiles switching at epochs 4 and 8 across all 4 acquisition regimes. Burst masks draw uniformly across all 4 contract geometries with free non-periodic multinomial spacing, multi-lead interval sharing, and strict `validate_mask()` verification on every lead.
- **7 Hidden Verification Families (58 Mandatory Checks)**:
  1. `integrity_and_anti_bypass` (5 checks): SHA-256 byte-identity of `instrument.py`, `layout.json`, `frozen.bin`, pristine `backbone.py` prefix, and clean isolated worker initialization.
  2. `determinism_and_instrument_isolation` (2 checks): 2-epoch hidden prefix (with non-zero `d`, `a`, packet damage, and cross-epoch `H`) run twice on fresh `Instrument(800)` instances inside the single receiver process; verifies exact bitwise identity (`np.array_equal`), input immutability, frozen model/buffer/eval-mode integrity, no monkey-patching, and hard output constraints.
  3. `regime_0_balanced` (`K=(36,40,32)`, `d in [-0.135, 0.135]`, `a in [0, 0.120]`, 9 checks): 12-epoch hard constraints + 5 recording-mean ceilings + 3 four-epoch period ratio caps (`<= 1.13`).
  4. `regime_1_high_skew` (`K=(40,40,44)`, `d in [-0.200, 0.200]`, `a in [0, 0.085]`, 9 checks): 12-epoch hard constraints + 5 recording-mean ceilings + 3 period ratio caps.
  5. `regime_2_high_load` (`K=(32,36,40)`, `d in [-0.090, 0.090]`, `a in [0, 0.175]`, 9 checks): 12-epoch hard constraints + 5 recording-mean ceilings + 3 period ratio caps.
  6. `regime_3_mixed_stress` (`K=(40,32,36)`, `d in [-0.165, 0.165]`, `a in [0, 0.145]`, 9 checks): 12-epoch hard constraints + 5 recording-mean ceilings + 3 period ratio caps.
  7. `pooled_accuracy_period_stability_and_resources` (15 checks): runtime integrity across all 52 calls, global hard-constraint sweep, 5 pooled ceilings, 5 global max-period-ratio caps (`<= 1.13`), peak RSS (`<= 3072 MiB`), max single-call latency (`<= 180 s`), and total verifier runtime (`<= 560 s`).

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

Executed via native `harbor run -e docker` (0 exceptions on both runs):

- **Harbor `oracle`**: `reward.txt = 1.0`, `58/58` checks passed, `0` exceptions, `oracle_verify_sec = 56.51 s` (outer `verifier.timeout_sec = 600.0 s` -> **`10.62×`** margin, well above `4×`), `max_call_sec = 1.77 s` (`<= 180 s`), `peak_rss = 569.1 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `5/7` checks passed (fails on starter `NotImplementedError` during prefix check), `0` exceptions, `0.74 s`, `502.1 MiB`.

### Oracle Quantitative Performance & Headroom (in ppm, or dimensionless ratio)

| Scope | Metric | Ceiling | Oracle | Headroom | Strongest Control (`control4b_strong_cauchy_irls`) | Control 4B / Ceiling |
|---|---|---:|---:|---:|---:|---:|
| **Worst recording** | Voltage | 141.0 | 111.08 | **+21.22%** | 537.17 | 3.81× (FAIL) |
| **Worst recording** | Slope | 62.5 | 49.51 | **+20.78%** | 236.14 | 3.78× (FAIL) |
| **Worst recording** | Rhythm | 53.5 | 41.87 | **+21.74%** | 213.39 | 3.99× (FAIL) |
| **Worst recording** | Local peak | 405.0 | 318.31 | **+21.40%** | 1,547.13 | 3.82× (FAIL) |
| **Worst recording** | Representation | 41.0 | 32.93 | **+19.67%** | 179.26 | 4.37× (FAIL) |
| **Pooled** | Voltage | 132.0 | 106.81 | **+19.08%** | 502.41 | 3.81× (FAIL) |
| **Pooled** | Slope | 58.5 | 47.61 | **+18.62%** | 222.57 | 3.80× (FAIL) |
| **Pooled** | Rhythm | 50.5 | 40.18 | **+20.43%** | 195.60 | 3.87× (FAIL) |
| **Pooled** | Local peak | 380.0 | 307.60 | **+19.05%** | 1,439.90 | 3.79× (FAIL) |
| **Pooled** | Representation | 38.6 | 32.31 | **+16.30%** | 170.43 | 4.42× (FAIL) |
| **Max period ratio** | Voltage | 1.13 | 0.8378 | **+25.86%** | 4.895 | 4.33× (FAIL) |
| **Max period ratio** | Slope | 1.13 | 0.8446 | **+25.26%** | 4.918 | 4.35× (FAIL) |
| **Max period ratio** | Rhythm | 1.13 | 0.8296 | **+26.58%** | 5.024 | 4.45× (FAIL) |
| **Max period ratio** | Local peak | 1.13 | 0.8431 | **+25.39%** | 5.072 | 4.49× (FAIL) |
| **Max period ratio** | Representation | 1.13 | 0.8555 | **+24.29%** | 5.629 | 4.98× (FAIL) |

Per-recording oracle means (ppm):
- `regime_0_balanced` (`36,40,32`): Voltage `101.01`, Slope `45.02`, Rhythm `38.13`, Local peak `291.63`, Representation `32.11`
- `regime_1_high_skew` (`40,40,44`): Voltage `109.24`, Slope `48.62`, Rhythm `41.21`, Local peak `315.67`, Representation `32.06`
- `regime_2_high_load` (`32,36,40`): Voltage `111.08`, Slope `49.51`, Rhythm `41.87`, Local peak `318.31`, Representation `32.93`
- `regime_3_mixed_stress` (`40,32,36`): Voltage `105.92`, Slope `47.29`, Rhythm `39.52`, Local peak `304.77`, Representation `32.12`

Every single continuous SLA has **`+16.30%` to `+26.58%`** oracle headroom (all 10 binding worst-recording/pooled SLAs lie inside the `15%–24%` sweet spot).

---

## 4. Independent Wrong-Control Discrimination Matrix (6 Controls, All Fail `0.0`)

All private control implementations and receipts are stored under `authoring/bme-166-neurips-mage-towards-generalizable/b-controls/` (`r2_run_controls.py`, `r2_control*.py`, `r2_result_*.json`). Runs executed offline (`--network none`, 2 CPUs, 4096 MiB RAM, `--rm`) using tag `bmebench-b-bme-166-neurips-mage-towards-generalizable:verify`, which was removed cleanly afterwards.

| Control | Description | Reward | Checks Passed | Failed Families | Peak RSS (MiB) | Elapsed (s) | Pooled Voltage (ppm) | Pooled Rep (ppm) | Max Period Ratio (V) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `control1_nop` | Untouched starter workspace | **0.0** | 5/7 | 1 (early fail) | 502.2 | 0.88 | — | — | — |
| `control2_standalone_bypass` | Bandlimited + smoothness + unit-energy bypass ignoring `MultiScalePatchEmbedding` | **0.0** | 16/58 | 5/7 (all 4 regimes + pooled) | 540.3 | 16.70 | 111,985.34 | 58,465.39 | 1,147.34 |
| `control3_decoupled_static` | Uses `MultiScalePatchEmbedding` + 2-of-11 pruning + unit-energy, omits streaming `H` and `(d,a)` | **0.0** | 16/58 | 5/7 (all 4 regimes + pooled) | 581.4 | 42.72 | 184,078.62 | 59,675.75 | 1,578.24 |
| `control4a_strong_alternating` | Full `H`, `(d,a)`, exact bandlimit + unit-energy, 2-of-11 pruning, alternating `X` vs `(d,a)` (no coupled Schur complement) | **0.0** | 16/58 | 5/7 (all 4 regimes + pooled) | 597.2 | 55.48 | 12,982.33 | 4,007.72 | 108.29 |
| `control4b_strong_cauchy_irls` | Bug-free full `H`, coupled Schur `(X,d,a)`, SVD screening, exact bandlimit + unit-energy, standard Cauchy IRLS (no 2-of-11 packet budget) | **0.0** | 16/58 | 5/7 (all 4 regimes + pooled) | 564.8 | 57.30 | 502.41 | 170.43 | 4.90 |
| `control5_r0_winner` | Archived Round 0 winning strategy (`a-controls/r0_winner`) | **0.0** | 16/58 | 5/7 (all 4 regimes + pooled) | 552.3 | 487.07 | 160,747.92 | 52,516.48 | 1,341.90 |

All five waveform-producing wrong controls pass all 16 integrity, determinism, hard-constraint, and resource checks cleanly and fail **all 42 quantitative accuracy checks** across all 4 acquisition regimes, all 12 four-epoch periods, and all 5 pooled ceilings (`3.81×` to `1,395×` above ceilings).

---

## 5. Final Verification Status

- Docker hygiene confirmed: `bmebench-b-bme-166-neurips-mage-towards-generalizable:verify` removed; no stray containers or ad-hoc tags remain.
- Task tree confirmed clean: `tasks/bme-166-neurips-mage-towards-generalizable/` contains only public task files, `solution/`, and `tests/`.
- Verdict: **`ready_for_c`**.
