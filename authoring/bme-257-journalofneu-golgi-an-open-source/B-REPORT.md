# Role B Blind Independent Verifier Report (`bme-257-journalofneu-golgi-an-open-source`)

## Verdict: `ready_for_c`

Role B independently verified the task, frozen `CONTRACT.md`-derived hidden verifier (`tasks/bme-257-journalofneu-golgi-an-open-source/tests/`), 5 independent wrong controls + 1 blind principled reference solver, and native Harbor 0.28.0 `oracle` and `nop` baselines following Role A's repair.

1. **Pre-Check (Anonymity, Authenticity, Contract Clarity): PASS**
   - Zero provenance leaks (no paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL) in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
   - `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` with default `root` user and 2-thread BLAS/OMP limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
   - Real-BME-Systems authenticity confirmed: preserves genuine upstream peripheral-nerve activating-function tapering (`_taper`), spatial activating function calculation (`load_af`), and Veraart selectivity / branch recruitment functions (`branch_ids_present`, `compute_branch_recruitment`, `_coalesce_offtarget_recruitment`, `compute_veraart_si`) in a coupled inverse electrode-cuff and fiber-excitability calibration problem.
   - `CONTRACT.md` is unambiguous, self-consistent, and matches all 12 hidden regimes × 12 preparations (`144` preparations) and all 10 unrounded SLA ceilings verbatim.

2. **Blind Verifier Fairness & Discrimination: PASS**
   - All **5 independent wrong controls** score **`reward = 0.0`**, including the clean, bug-free, full joint Schur-complement Gauss-Newton **strong-competent-baseline** (`huber_joint`), which fails **14/177 checks** (failing **all 10/10 SLA limits** and **4/12 regimes**).
   - Role B's completely blind independent principled reference solver (`principled`, zero hardcoded priors) passes **177/177 checks (`reward = 1.0`)** with **`+14.23%` to `+21.13%`** headroom across all 10 SLA limits and peak RSS `658.62 MiB` (`< 3 GiB`).

3. **Native Harbor 0.28.0 Double Baseline: `oracle = 1.0`, `nop = 0.0` (0 Exceptions)**
   - Harbor `oracle`: **`reward = 1.0`**, **`177/177` pass (`0` fail)**, `0` exceptions, verifier elapsed **`77.30s`** (`pipeline.py` batch `68.12s`, `7.76×` timeout margin vs `verifier.timeout_sec = 600.0s`), peak RSS **`658.94 MiB`** (`< 3072 MiB`).
   - **Oracle headroom across all 10 continuous SLAs**: **`+15.27%` to `+23.93%`** (every single axis cleanly inside the `15%–24%` sweet spot!).
   - Harbor `nop`: **`reward = 0.0`**, **`3/28` pass (`25` fail)**, `0` exceptions, verifier elapsed **`5.01s`**.

---

## Independent Verifier Architecture (`tasks/bme-257-journalofneu-golgi-an-open-source/tests/`)

1. **`tests/hidden_phantoms.py`**: Self-contained anisotropic peripheral nerve cuff forward model, reference scorer (`ref_load_af`, `ref_drives`, `ref_thresholds`, `ref_summarize`), and 12-regime × 12-preparation (`144` preparations) hidden generator strictly derived from `CONTRACT.md`:
   - 4-row × 5-column cylindrical cuff (`72°` cyclic pitch), 4 physically displaced lead-field banks (`bank` shape `(P, 4, 20)`), curved 3D multi-fascicle fibers (`F=72`, `L=83`), interleaved distal branches `0` and `1`, anisotropic volume conductor with insulating cuff confinement, `E=3` epochs, `M=96` calibration sweeps (`width in [48, 620] µs`), `M_test=48` withheld test sweeps (`width in [35, 920] µs`, balanced bipolar/guarded/distributed patterns), 17 amplitudes `np.geomspace(0.025, 6.4, 17)`.
   - Zero-sum sweep offsets per epoch before masking, ordinary scatter (`0.034–0.045`), per-fiber preferentially directional spike-attribution errors (`7%–16%`, `0.30–1.05` log units, `90%–98%` single-signed per fiber), individual missingness (`8%–20%`), and whole fiber-epoch gaps (`2%–12%`).
   - **12 Distinct Hidden Regimes**:
     1. `nominal_balanced`
     2. `large_displacement_mix` (strong multi-bank displacement, near-corner simplex mixes)
     3. `extreme_contact_coupling` (severe per-contact gain heterogeneity `gain_sigma=0.52`)
     4. `heavy_sweep_offsets` (heavy-tailed `t(df=3.5)` zero-sum sweep offsets `sigma=0.40` + drift)
     5. `high_directional_spike_errors` (16% directional spike-attribution errors, 97% single-signed per fiber)
     6. `asymmetric_crosstalk_bursts` (15% burst/clustered directional crosstalk errors, 98% single-signed)
     7. `heavy_missing_and_epoch_gaps` (20% individual missingness + 12% whole fiber-epoch gaps)
     8. `width_extrapolation_stress` (narrow/mid-band calibration widths extrapolated to `[35, 920] µs`)
     9. `curved_interleaved_branches` (high 3D curvature + 50% branch interleaving under cuff)
     10. `wide_diameter_chronaxie_spread` (bimodal diameter `[2.5, 15] µm` + wide individual `rho`/`tau` scatter)
     11. `coupled_drift_and_outliers` (simultaneous bank shift, strong gain spread, heavy offsets, 14% directional outliers, skewed widths, 13% missingness)
     12. `high_scatter_low_snr` (elevated ordinary reading scatter `sigma=0.045` + 10% directional outliers)

2. **`tests/verifier.py` & `tests/test.sh`**:
   - **Family `contract_and_anti_bypass` (9 checks)**: exact SHA-256 immutability of `pipeline.py`, exact prefix SHA-256 immutability of `steering.py` (before `def calibrate(`) and `selectivity.py` (before `def excitability(`), function signatures, smoke-fixture (`E=1, F=4, M=8, L=19`) interface & bounds, two-stage execution tracing (`steering.calibrate` & `selectivity.excitability`), input/`bank`/`offsets` immutability, determinism & batch-order independence (`max_diff <= 1e-9`), and boundary missing-epoch/heavy-NaN robustness.
   - **Family `execution_and_resources` (2 checks)**: fresh isolated execution of `/workspace/pipeline.py` on 144 freshly generated `input*.npz` studies in a `TemporaryDirectory` (cleaned on exit), plus peak child RSS `<= 3 GiB`.
   - **12 Regime Families (156 checks)**: 12 per-preparation uncompressed NPZ (`<= 65536` bytes), dtype `float64`, finiteness, shapes, bounds (`mix in [0,1]`, `gain in [0.2,3.5]`, `rho in [0.5,180]`, `tau in [15,1200]`), normalizations (`<= 1e-7`), plus 1 per-regime worst-case SLA check per regime.
   - **Family `sla_summary` (10 checks)**: all 10 unrounded pooled and worst-regime SLA ceilings from `CONTRACT.md`.
   - **Total hidden checks**: `9 + 2 + 156 + 10 = 177`.

---

## Discrimination Control Matrix (Against Frozen `/tests/test.sh`)

| Candidate / Control | Reward | Pass / Total | Fails | Drive (Pool / Worst) | Threshold (Pool / Worst) | Miss (Pool / Prio) | False (Pool / Prio) | Curve (Pool / Worst) |
|---|---:|---:|---:|---|---|---|---|---|
| **Limit (`CONTRACT.md`)** | `1.0` | `177 / 177` | `0` | `0.00360 / 0.00430` | `0.01110 / 0.01350` | `0.00193 / 0.00219` | `0.00120 / 0.00179` | `0.01125 / 0.01315` |
| Control 1: `nop` (starter) | **`0.0`** | `3 / 28` | `25` | N/A | N/A | N/A | N/A | N/A |
| Control 2: `standalone_bypass` | **`0.0`** | `2 / 28` | `26` | N/A (caught by SHA-256 & anti-bypass) | N/A | N/A | N/A | N/A |
| Control 3: `decoupled_static` | **`0.0`** | `155 / 177` | `22` | `0.36181 / 0.47539` | `0.49124 / 0.61623` | `0.08133 / 0.08767` | `0.05345 / 0.08025` | `0.11154 / 0.14478` |
| Control 4: `decoupled_2stage` | **`0.0`** | `155 / 177` | `22` | `0.01260 / 0.02805` | `0.03285 / 0.05675` | `0.00581 / 0.00818` | `0.00350 / 0.00701` | `0.01815 / 0.02379` |
| Control 5: `huber_joint` (**strong-competent-baseline**) | **`0.0`** | `163 / 177` | `14` | **`0.00367 / 0.00461`** | **`0.01373 / 0.02035`** | **`0.00256 / 0.00336`** | **`0.00149 / 0.00286`** | **`0.01181 / 0.01521`** |
| Blind Reference: `principled` | **`1.0`** | `177 / 177` | `0` | `0.00302 / 0.00361` | `0.00921 / 0.01077` | `0.00166 / 0.00173` | `0.00099 / 0.00145` | `0.00950 / 0.01047` |

---

## Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

| Metric | `CONTRACT.md` Limit | Harbor `oracle` | Oracle Headroom | `huber_joint` (Strong Baseline) | Blind Reference (`principled`) |
|---|---:|---:|---:|---:|---:|
| `drive_pooled` | `0.00360` | `0.0029525` | **`+17.99%`** | `0.0036659` (`-1.83%`, FAIL) | `0.0030215` (`+16.07%`) |
| `drive_worst` | `0.00430` | `0.0036100` | **`+16.05%`** | `0.0046077` (`-7.16%`, FAIL) | `0.0036112` (`+16.02%`) |
| `threshold_pooled` | `0.01110` | `0.0090571` | **`+18.40%`** | `0.0137315` (`-23.71%`, FAIL) | `0.0092117` (`+17.01%`) |
| `threshold_worst` | `0.01350` | `0.0102828` | **`+23.83%`** | `0.0203517` (`-50.75%`, FAIL) | `0.0107684` (`+20.23%`) |
| `miss_pooled` | `0.00193` | `0.0016353` | **`+15.27%`** | `0.0025613` (`-32.71%`, FAIL) | `0.0016554` (`+14.23%`) |
| `miss_worst` | `0.00219` | `0.0016663` | **`+23.92%`** | `0.0033628` (`-53.55%`, FAIL) | `0.0017272` (`+21.13%`) |
| `false_pooled` | `0.00120` | `0.0009677` | **`+19.35%`** | `0.0014899` (`-24.15%`, FAIL) | `0.0009881` (`+17.66%`) |
| `false_worst` | `0.00179` | `0.0013616` | **`+23.93%`** | `0.0028647` (`-60.04%`, FAIL) | `0.0014526` (`+18.85%`) |
| `curve_pooled` | `0.01125` | `0.0094769` | **`+15.76%`** | `0.0118073` (`-4.95%`, FAIL) | `0.0094966` (`+15.59%`) |
| `curve_worst` | `0.01315` | `0.0102750` | **`+21.86%`** | `0.0152120` (`-15.68%`, FAIL) | `0.0104699` (`+20.38%`) |

- **Harbor `oracle`**: `reward.txt = 1.0`, `177/177` pass, `0` exceptions, `oracle_verify_sec = 77.3s` (`pipeline_elapsed_sec = 68.12s`, `7.76×` timeout margin vs `600.0s`), `peak_rss = 658.94 MiB`.
- **Harbor `nop`**: `reward.txt = 0.0`, `3/28` pass (`25` fail), `0` exceptions, `verify_sec = 5.01s`.
- **Docker hygiene**: Manual verification image `bmebench-b-bme-257-journalofneu-golgi-an-open-source:verify` removed; zero orphaned containers.
