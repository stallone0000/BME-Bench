# Role B Blind Independent Verification Report (Round 1) — `bme-311-scienceadvan-myogestic-emg-interfa`

## Verdict: `needs_a_repair`

Role A's Round-1 repair resolved all 7 major Round-0 architectural defects: the updated `solution/` is a principled, genuinely general spatial-covariance HD-sEMG decoder that passes **26 / 27** checks on a brand-new, strictly `CONTRACT.md`-compliant blind independent verifier (fresh seed `20261231`, 2–4 motor pools per digit, variable 380–720 tick streams, bidirectional non-prescribed fatigue, fractional & dynamic bracelet slips, noisy/intermittent poor contacts, mains offset/steps, gain drift, elevated noise, involuntary bursts/twitches, and compound stress), while all 4 independent wrong controls fail (`reward = 0.0`) by large margins (`1.45x–4.23x` above ceilings).

However, **native Harbor 0.28.0 `oracle` fails (`reward = 0.0`, `26/27`)** due to one clear, systematic bug in `solution/filters.py` (`ORACLE_UNBOUNDED_SHIFT_TELEPORT`), plus narrow oracle headroom (`< 15%`) on pooled `hold_error` (`+11.0%`), pooled `closing_error` (`+10.7%`), and `r08_fatigue_spectral` `closing_error` (`+4.8%`) driven by `solution/features.py`'s 36-ms cubic detrend attenuating fatigued low-band EMG (`20–180 Hz`) and narrow gain clipping in `solution/filters.py`.

---

## 0. Pre-Check Summary (Passed)

- **Day-1 Anonymity & Provenance**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, username, hostname, shared path, or mirror leaks found in `instruction.md`, `task.toml`, or `environment/**`. All 14 public file SHA-256 digests match `PUBLIC-HANDOFF.md`. Zero symlinks.
- **Dockerfile & Base Image**: Uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Authentic headless HD-sEMG proportional hand controller integrated through real upstream `acquisition.py` (`decode_be_int16`, 38-ch `>i2` at `0.000286 mV/count`), `conditioning.py` (causal stateful 5-harmonic `NotchFilter`), `pipeline.py` (`Pipeline`, `Stream` 2×16 circular spatial smoother + 360-sample buffer, `Session`), `recipes/features.py`, and `outputs/filters.py` (`GaussianFilter(3, 1.0)`).

---

## 1. Independent Blind Hidden Verifier (`tasks/bme-311-scienceadvan-myogestic-emg-interfa/tests/`)

Designed, updated, and frozen strictly from `CONTRACT.md` prior to reading `solution/`:

- **Files**: `tests/test.sh`, `tests/run_verifier.py`, `tests/phantom_sim.py` (`27` hidden test cases across `6` verification families, `master_seed = 20261231`, `25,760` total live ticks across 48 independently calibrated wearers).
- **6 Verification Families**:
  1. `integrity_and_antibypass` (4 checks): Exact SHA-256 of all 9 immutable shipped files, exact protected-prefix SHA-256 up to `# Extension point\n` in `recipes/features.py` and `outputs/filters.py`, pre- and post-evaluation anti-monkey-patch module/qualname verification, and zero workspace file mutation during evaluation.
  2. `interface_purity_causality` (2 checks): `describe(emg, envelope)` purity, exact determinism, input immutability, silent-window stability, and length `0..1100`; strict causal prefix invariance (`<= 1e-9` across diverging suffix), cross-wearer isolation in a reused interpreter, and synthetic short-array arbitrary-record `Controller` probe validity/determinism/immutability.
  3. `boundary_stability_and_budget` (2 checks): Short 40-tick silent calibration probe + 300-tick silent/near-rail (`±30000` int16 counts) numerical stability & safety compliance; peak RSS `< 3 GiB`.
  4. `actuation_and_servo_invariants` (1 aggregate check across all 48 wearers, `25,760` live ticks): `[0, 1]` bounds, `sum(u) <= 2.6`, `|Δu| <= 0.20` (tol `1e-9`), and exact `exp(-k²/2)` servo pose verification to `1e-9`.
  5. `pooled_clinical_slas` (5 checks): Exact `CONTRACT.md` pooled RMSE ceilings (`hold_error <= 0.0404`, `open_fine <= 0.0256`, `closing_error <= 0.060`, `release_error <= 0.072`, `hold_motion <= 0.01745`).
  6. `per_regime_adversarial_slas` (13 checks): All 12 regimes (4 independently calibrated wearers each, varying 2–4 motor pools/digit, stream lengths `380–720` ticks, peak-channel RMS `0.26–0.46 mV`, baseline noise `0.009–0.016 mV`, alternating 50/60 Hz mains, up to 3 simultaneous digits with `sum(y) <= 2.53`, ramp speeds `<= 0.105/tick`) checked against `CONTRACT.md` regime ceilings (`hold <= 0.065`, `fine <= 0.0395`, `close <= 0.068`, `rel <= 0.0845`, `mot <= 0.0245`) plus `>= 11/12` regimes with `hold_motion <= 0.0212`.

---

## 2. Wrong-Control, Harbor Double-Baseline & Diagnostic Ablation Matrix

All runs executed on `cpus=2` with `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`:

| Candidate | Reward | Cases Passed | Elapsed (s) | Pooled Hold (`<=0.0404`) | Pooled Open/Fine (`<=0.0256`) | Pooled Closing (`<=0.0600`) | Pooled Release (`<=0.0720`) | Pooled Motion (`<=0.01745`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle` (`solution/`)** | **0.0** | **26 / 27** | **78.72** | **0.03596** (`+11.0%`) | **0.02038** (`+20.4%`) | **0.05359** (`+10.7%`) | **0.05550** (`+22.9%`) | **0.01361** (`+22.0%`) |
| *Ephemeral Ablation A (2-line shift-teleport fix)* | *1.0* | *27 / 27* | *72.09* | *0.03438* (`+14.9%`) | *0.02038* (`+20.4%`) | *0.05193* (`+13.4%`) | *0.05553* (`+22.9%`) | *0.01322* (`+24.3%`) |
| Harbor `nop` | 0.0 | 11 / 27 | 46.27 | 0.66403 | 0.11302 | 0.44526 | 0.39208 | 0.00000 |
| Control 1: `control1_nop` | 0.0 | 11 / 27 | 41.28 | 0.66403 | 0.11302 | 0.44526 | 0.39208 | 0.00000 |
| Control 2: `control2_standalone_bypass` | 0.0 | 11 / 27 | 35.93 | 0.66403 | 0.11302 | 0.44526 | 0.39208 | 0.00000 |
| Control 3: `control3_decoupled_static` | 0.0 | 8 / 27 | 45.01 | *slew violation* | *slew violation* | *slew violation* | *slew violation* | *slew violation* |
| Control 4: `control4_strong_competent_baseline` | 0.0 | 9 / 27 | 92.78 | 0.10711 (`-165%`) | 0.10822 (`-323%`) | 0.11404 (`-90%`) | 0.10418 (`-45%`) | 0.03989 (`-129%`) |

### Per-Regime Breakdown: Harbor `oracle` vs `control4_strong_competent_baseline` vs Ceilings

Regime ceilings: `hold <= 0.0650`, `fine <= 0.0395`, `close <= 0.0680`, `rel <= 0.0845`, `mot <= 0.0245` (`>=11/12 <= 0.0212`).

| Regime | Harbor `oracle` (`hold / fine / close / rel / mot`) | `control4_strong_competent_baseline` (`hold / fine / close / rel / mot`) |
|---|---|---|
| `r01_baseline_simultaneous` | `0.0254 / 0.0185 / 0.0444 / 0.0559 / 0.0122` (PASS) | `0.0547 / 0.0555 / 0.0810 / 0.0660 / 0.0426` (FAIL 3/5) |
| `r02_fast_transitions_fine` | `0.0257 / 0.0179 / 0.0485 / 0.0544 / 0.0118` (PASS) | `0.0536 / 0.0502 / 0.0888 / 0.0635 / 0.0384` (FAIL 3/5) |
| `r03_shift_static` | `0.0290 / 0.0183 / 0.0498 / 0.0529 / 0.0130` (PASS) | `0.2215 / 0.1689 / 0.2009 / 0.1604 / 0.0361` (FAIL 5/5) |
| `r04_shift_dynamic` | `0.0449 / 0.0223 / 0.0687 / 0.0575 / 0.0170` (**FAIL close**) | `0.1916 / 0.1199 / 0.1511 / 0.1166 / 0.0387` (FAIL 5/5) |
| `r05_motion_transients` | `0.0282 / 0.0187 / 0.0493 / 0.0565 / 0.0125` (PASS) | `0.0523 / 0.0610 / 0.0832 / 0.0756 / 0.0412` (FAIL 3/5) |
| `r06_poor_contact` | `0.0260 / 0.0190 / 0.0468 / 0.0519 / 0.0116` (PASS) | `0.0707 / 0.1566 / 0.1064 / 0.1278 / 0.0397` (FAIL 5/5) |
| `r07_line_pickup` | `0.0241 / 0.0171 / 0.0446 / 0.0560 / 0.0121` (PASS) | `0.0495 / 0.0810 / 0.0717 / 0.0884 / 0.0384` (FAIL 4/5) |
| `r08_fatigue_spectral` | `0.0474 / 0.0209 / 0.0647 / 0.0486 / 0.0151` (PASS; tight close `+4.8%`) | `0.0697 / 0.0533 / 0.0955 / 0.0591 / 0.0438` (FAIL 4/5) |
| `r09_electrode_gain_drift` | `0.0455 / 0.0225 / 0.0466 / 0.0667 / 0.0125` (PASS) | `0.0754 / 0.0625 / 0.0892 / 0.0849 / 0.0428` (FAIL 5/5) |
| `r10_elevated_noise` | `0.0239 / 0.0207 / 0.0499 / 0.0538 / 0.0112` (PASS) | `0.0434 / 0.0624 / 0.0638 / 0.0865 / 0.0360` (FAIL 3/5) |
| `r11_involuntary_activity` | `0.0397 / 0.0225 / 0.0535 / 0.0564 / 0.0168` (PASS) | `0.0603 / 0.0851 / 0.0907 / 0.0768 / 0.0398` (FAIL 3/5) |
| `r12_compound_clinical` | `0.0478 / 0.0236 / 0.0601 / 0.0559 / 0.0149` (PASS) | `0.1402 / 0.2021 / 0.1477 / 0.1652 / 0.0391` (FAIL 5/5) |

---

## 3. Exact Defects Requiring Role A Repair (Actionable One-Pass Checklist)

1. **`ORACLE_UNBOUNDED_SHIFT_TELEPORT` (`solution/filters.py:206-214`)** — *Causes `reward = 0.0` on `r04_shift_dynamic` and fails `r03_shift_static` on independent seeds*:
   - `CONTRACT.md` specifies: *"Displacement relative to calibration lies in [-2,2] rows and can be fractional, static, or vary smoothly by up to 0.5 row per tick."*
   - `solution/filters.py:206-214` caps `abs(self.positions - self.shift)` at `1.0` and `abs(self.positions - self.anchor)` at `1.5`, capping the maximum discontinuity penalty at `~0.079` regardless of jump distance.
   - **Reproducible counterexample**: On `r04_shift_dynamic` wearer 1 (`master_seed=20261231`, 2-pool digits at centers `[8.30, 2.65, 0.27, 5.20]`, primary cols `[1, 0, 1, 1]`, true shift `-1.50`), after `model.shift` is solidly locked at `-1.33` (`anchor=-1.45, support=1.0`), tick `t=407` teleports **`+3.33` rows in one tick** (`-1.33 -> +2.00`) onto the aliased neighbor digit (`d=3` at `5.20+1.83=7.03` vs `d=0` at `8.30-1.50=6.80`), oscillating `-1.50 <-> +2.00` through `t=419` (`max_err = 0.721`). This drives wearer 1 to `hold=0.0805, close=0.1084` (vs `w0/w2/w3`: `hold=0.021–0.026, close=0.042–0.058`) and fails `r04_shift_dynamic` (`closing_error = 0.06874 > 0.06800`). Across 5 independent seeds (`20261231`, `20260311`, `1001`, `2002`, `3003`), the same single-tick teleport bug also fails `r03_shift_static` on `seed=2002` (`hold_error = 0.0652 > 0.0650`, max single-tick jump `3.67` rows) and produces `>2.1`-row single-tick teleports on `seed=20260311` (`2.67` rows) and `seed=1001` (`2.17` rows).
   - **Verified Fix**: Once placement has locked (`self.support > 0.35`), enforce monotonic continuity / penalize physically impossible jumps (`|pos - shift| > 0.67` row/tick) while preserving full `[-2, +2]` acquisition before initial lock. In Ephemeral Ablation A, this 2-line change alone flipped the frozen verifier from `26/27 (0.0)` to **`27/27 (1.0)`** (`pooled hold=0.03438`, `pooled close=0.05193`).

2. **`ORACLE_LOW_HEADROOM_AND_FATIGUE_DETREND_BIAS` (`solution/features.py:11-20`, `solution/filters.py:179`, & tight `CONTRACT.md` ceilings)**:
   - Even with Defect 1 fixed (Ablation A), pooled `hold_error` (`0.03438 / 0.04040`, `+14.9%`), pooled `closing_error` (`0.05193 / 0.06000`, `+13.4%`), and worst-regime `r08_fatigue_spectral` `closing_error` (`0.06474 / 0.06800`, `+4.8%`) fall below the `>= 15%` oracle headroom requirement on general `CONTRACT.md`-compliant workloads.
   - **Root causes**:
     - `solution/features.py` projects out a cubic polynomial (`vander(72, 4)`) strictly over the short `36 ms` (`72`-sample) tick, which acts as a `~45–55 Hz` high-pass filter and attenuates `20–180 Hz` fatigued EMG RMS by **~6.4–7.0%** relative to `30–390 Hz` (verified in Ablation C: replacing it with a causal HPF over the 360-sample buffer immediately drops `r08_fatigue_spectral` from `hold=0.0474, close=0.0647` to `hold=0.0368, close=0.0569`; note a 3rd/4th-order `~17–18 Hz` causal filter or multi-tick baseline estimator is needed to also retain strong `<15 Hz` motion rejection in `r12_compound_clinical`).
     - `solution/filters.py:179` clips electrode gain compensation to `[0.77, 1.28]` despite `CONTRACT.md` allowing electrode gains in `[0.55, 1.55]` (`1/gain` in `[0.645, 1.818]`).
     - `CONTRACT.md`'s pooled `hold_error` (`0.0404`), pooled `closing_error` (`0.0600`), and per-regime `closing_error` (`0.0680`, only `1.13x` pooled) are tight against irreducible finite-sample variance across 2–4 pool anatomies and non-prescribed fatigue/gain drift, while `control4_strong_competent_baseline` fails every axis by **`1.45x–4.23x`** (`hold=0.1071`, `fine=0.1082`, `close=0.1140`, `rel=0.1042`, `mot=0.0399`). Fixing Defect 1 + improving fatigue-band/gain handling (and, if needed, relaxing the tightest `hold_error`/`closing_error` ceilings by ~5–8% in `CONTRACT.md` to sit squarely in the `15%–24%` sweet spot) will achieve `reward = 1.0` with comfortable `>= 15%` headroom on every continuous SLA while keeping `control4` well above `0.0` failure.
