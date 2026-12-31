# Role B Blind Independent Grader & Verification Report (Round 1)

**Task ID:** `bme-257-journalofneu-golgi-an-open-source` (`T07_NRE`, `neuro-signal`)  
**Status:** `ready_for_c`  
**Verifier Architecture:** Harbor 0.28.0 main-container `/tests/test.sh` (no `tests/Dockerfile`, offline `allow_internet = false`, `2` CPU cores, `<= 3 GiB` peak child RSS, `600s` total timeout).

---

## 1. Pre-Check: Blind Independence, Day-1 Anonymity & Authenticity

1. **Strict Blindness:** Designed, implemented, and calibrated `/tests/` (`phantom_gen.py`, `probe_runner.py`, `grade.py`, `test.sh`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `PUBLIC-HANDOFF.md` before ever inspecting `solution/`.
2. **Public SHA-256 Manifest & Zero Provenance Leaks:** All 9 public files in `PUBLIC-HANDOFF.md` matched SHA-256 digests verbatim. Automated regex scan and manual review across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title/author/venue/DOI/arXiv/GitHub/local-host/user/mirror leaks and zero archives or symlinks.
3. **Container Hygiene:** `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
4. **Real-BME-Systems Authenticity:** The task preserves the real upstream peripheral nerve activating-function operator (`steering.py`: `_taper`, `load_af`, `peak_af`, `drives`) and Veraart branch recruitment/selectivity engine (`selectivity.py`: `branch_ids_present`, `compute_branch_recruitment`, `_coalesce_offtarget_recruitment`, `compute_veraart_si`, `thresholds`, `summarize`), posing a genuine coupled nonlinear cuff calibration + latent within-pool unit tracking + rank-1 recording artifact + faulty differential current monitor inverse problem.
5. **Contract Clarity:** `CONTRACT.md` defines exact array shapes, dtypes, bounds, normalizations, forward physics, recording model, all 5 scoring metrics, both aggregation levels (pooled and worst-regime including miss/false operating priorities), probe rules, and resource gates with zero contradictions or ambiguities.

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

The verifier runs `118` total mandatory checks grouped into `10` families (`reward.txt = 1.0` iff `118/118` pass):

- **`integrity_and_contract` (4 checks):** Byte-for-byte SHA-256 verification of `pipeline.py`, `smoke.py`, and the frozen prefixes before the first `def calibrate(` in `steering.py` (2,236 bytes) and `def excitability(` in `selectivity.py` (5,703 bytes).
- **`interface_probes` (6 checks, subprocess <= 120s, RSS <= 3 GiB):**
  - 3-argument positional signature checks for `steering.calibrate` and `selectivity.excitability`.
  - Public fixture (`smoke.fixture()`) staged vs `pipeline.run` consistency, bounds, normalizations (`<= 1e-7`), uncompressed NPZ size (`<= 65536` bytes), and byte-level input immutability.
  - Full-size `probe1` (`E=3, F=72, M=96, L=83`) validity + immutability of `study`, `bank`, `offsets`, and `peak`.
  - High-missingness stress `probe2` (extra missing fiber-epoch tracks including a fiber missing across all 3 epochs, a sweep with `48 >= 40` missing slots, and an all-NaN monitor epoch) validity + immutability.
  - Stateless repeat determinism: re-running `probe1` after `probe2` in the same process must match all 4 arrays within `1e-9` max absolute error.
- **6 Distinct Adversarial Hidden Regimes (`16` independent preparations each = `96` scored studies, executed freshly in one `pipeline.py` batch subprocess <= 480s, RSS <= 3 GiB):**
  1. **`r0_balanced_multi_artifact`:** Interior cuff pose mixtures, uneven contact coupling (`spread=0.36`), moderate block relabeling (`55%`), rank-1 `h*z` (RMS `0.12–0.16`), `65%` monitor availability with `8%` signed faults, `7.5%` directional spike errors, `5%` missingness + `2–4` missing fiber-epoch tracks (`sigma_eps=0.040`).
  2. **`r1_heavy_relabel_bursts`:** Aggressive within-pool template refreshes (`92%` relabel probability, `75%` full 6-fiber derangements in blocks 1–3) combined with bursty directional spike-sorting errors (`11.5%` rate, `55%` bursts of 2–4 sweeps, `90%` preferred sign per fiber; `sigma_eps=0.039`).
  3. **`r2_width_coupled_artifact`:** Strong rank-1 differential artifact `h*z` (RMS `0.18–0.23`) tightly correlated with `ln(width)` (`|r| = 0.62–0.78`) and strong block-boundary steps (`0.80`; `sigma_eps=0.040`).
  4. **`r3_drift_and_monitor_faults`:** Severe sweep delivery drift + step shifts + `20%` heavy-tailed spikes (`a` RMS `0.28–0.40`), paired with sparse (`55%`) and heavily faulted (`22%` signed faults of `0.22–0.62` log units) differential monitor readbacks (`sigma_eps=0.039`).
  5. **`r4_extreme_cuff_coupling`:** Boundary/sparse simplex `mix` (1–2 zero banks, including single-bank epochs), extreme contact coupling spread (`gain_spread=0.52`, fouled low-gain and hyper-coupled contacts), and strongly curved/twisted fascicles (`curvature=1.45`; `sigma_eps=0.038`).
  6. **`r5_high_dropout_asymmetric`:** Heavy missingness (`10%` individual/burst dropout + `6–9` missing fiber-epoch tracks traveling with permuted tracks), `92%` single-sign directional spike errors, and lower-threshold population scaling (`rho_scale=0.82`) stressing false-priority activation (`sigma_eps=0.039`).
- **`pooled_and_worst_slas` (10 checks):** Exact unrounded contract ceilings on all 5 pooled metrics (`Drive`, `Threshold`, `Miss`, `False`, `Curve`) and all 5 worst-regime metrics (`Drive`, `Threshold`, `Miss-priority = (2m+f)/3`, `False-priority = (m+2f)/3`, `Curve`) evaluated against 48 independent noiseless test sweeps/epoch (`[35, 920]` µs, bipolar/guarded/distributed).
- **`resource_gates` (2 checks):** Batch execution time (`<= 480s`), peak child RSS (`<= 3,145,728 KiB`), exit code `0`, and total verifier time (`<= 600s`).

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`:** `reward = 1.0`, `0` exceptions, `118/118` passed.
  - Probe subprocess: `2.624s` (limit `120s`), peak RSS `128,844 KiB` (`126 MiB` / `3072 MiB`).
  - Batch subprocess (96 studies): `62.397s` (limit `480s`), peak RSS `472,316 KiB` (`461 MiB` / `3072 MiB`).
  - Total verifier runtime: **`77.486s`** (`verifier.timeout_sec = 600s` is **`7.74x`** oracle verify time, exceeding `>= 4x`).
- **`nop`:** `reward = 0.0`, `0` exceptions, `6/118` passed (integrity + total time only; fails interface probes, batch execution, and all 6 regimes / 10 SLAs).

### Oracle Accuracy & Headroom Table (All 10 Continuous SLAs)

| SLA Metric | Oracle Score | Contract Limit | Headroom | Status |
|---|---:|---:|---:|:---:|
| `pooled_drive` | `0.002551` | `0.003400` | `+24.97%` | PASS |
| `pooled_threshold` | `0.005763` | `0.007270` | `+20.73%` | PASS |
| `pooled_miss` | `0.000973` | `0.001270` | `+23.42%` | PASS |
| `pooled_false` | `0.000631` | `0.000775` | `+18.64%` | PASS |
| `pooled_curve` | `0.007163` | `0.009180` | `+21.98%` | PASS |
| `worst_drive` | `0.002705` | `0.003800` | `+28.81%` | PASS |
| `worst_threshold` | `0.006607` | `0.008460` | `+21.90%` | PASS |
| `worst_miss_priority` | `0.000975` | `0.001310` | `+25.60%` | PASS |
| `worst_false_priority` | `0.000863` | `0.001100` | `+21.52%` | PASS |
| `worst_curve` | `0.007488` | `0.009670` | `+22.56%` | PASS |

### Per-Regime Oracle Means

| Regime | Drive | Threshold | Miss | False | Miss-Prio | False-Prio | Curve |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r0_balanced_multi_artifact` | `0.00251` | `0.00554` | `0.00095` | `0.00061` | `0.00084` | `0.00073` | `0.00718` |
| `r1_heavy_relabel_bursts` | `0.00255` | `0.00524` | `0.00091` | `0.00057` | `0.00080` | `0.00068` | `0.00703` |
| `r2_width_coupled_artifact` | `0.00249` | `0.00661` | `0.00109` | `0.00075` | `0.00097` | `0.00086` | `0.00749` |
| `r3_drift_and_monitor_faults` | `0.00253` | `0.00566` | `0.00096` | `0.00064` | `0.00085` | `0.00075` | `0.00714` |
| `r4_extreme_cuff_coupling` | `0.00271` | `0.00577` | `0.00101` | `0.00054` | `0.00086` | `0.00070` | `0.00714` |
| `r5_high_dropout_asymmetric` | `0.00253` | `0.00576` | `0.00091` | `0.00067` | `0.00083` | `0.00075` | `0.00700` |

---

## 4. Mandatory Discrimination Controls (`6/6` Wrong Controls Fail `0.0`)

All 6 controls were executed end-to-end through the frozen `/tests/test.sh` (scripts and JSON outputs stored privately in `authoring/bme-257-journalofneu-golgi-an-open-source/b-controls/`):

| Control | Description | Pass / Total | Pooled Drive | Pooled Thresh | Pooled Miss | Pooled False | Pooled Curve | Failed Regimes | Reward |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `nop` | Untouched starter workspace (`NotImplementedError`) | `6 / 118` | — | — | — | — | — | All 6 + probes + batch | **`0.0`** |
| `standalone_bypass` | Corrupts `steering.py` prefix, returns uncalibrated defaults | `107 / 118` | `0.46351` | `1.04526` | `0.04688` | `0.21964` | `0.15989` | Integrity + All 6 + 10 SLAs | **`0.0`** |
| `decoupled_static` | Contract-compliant block-0-only static fit (ignores blocks 1–3, `pi`, `h*z`, monitor) | `108 / 118` | `0.18405` | `0.27581` | `0.03558` | `0.03172` | `0.06104` | All 6 + 10 SLAs | **`0.0`** |
| `r0_winning_strategy` | Archived Round 0 winning strategy (full joint robust GN on `mix/gain/rho/tau/a` + multi-start pose search, without `pi`, `h*z`, monitor) | `108 / 118` | `0.22619` | `0.34528` | `0.06182` | `0.03809` | `0.07404` | All 6 + 10 SLAs | **`0.0`** |
| `strong_competent_2stage` | Competent 2-stage solver implementing all 5 mechanisms (early field cal -> Hungarian `pi` + rank-1 `h*z` + monitor + shared `rho/tau`, no post-tracking joint field refit) | `108 / 118` | `0.02959` | `0.04330` | `0.00500` | `0.00340` | `0.01693` | All 6 + 10 SLAs | **`0.0`** |
| `strong_oracle_arch_huber` | Ultra-strong full 504×504 joint GN implementing all 5 coupled mechanisms using standard Huber M-estimation instead of redescending inlier rejection | `111 / 118` | `0.00326` | **`0.00989`** | **`0.00142`** | **`0.000885`** | `0.00848` | `r1`, `r2`, `r4` + 7/10 SLAs (`worst_drive=0.00451`, `worst_T=0.01678`, `worst_MP=0.00150`, `worst_FP=0.00127`) | **`0.0`** |
| **`oracle` (Harbor)** | Reference solution (`solution/solve.sh`) | **`118 / 118`** | **`0.00255`** | **`0.00576`** | **`0.00097`** | **`0.000631`** | **`0.00716`** | **None (0/6)** | **`1.0`** |

All 6 wrong controls (including the archived Round 0 winning strategy and the ultra-strong full-joint Huber baseline) score `0.0`, while the native Harbor `oracle` passes `1.0` with `+18.6%` to `+28.8%` fair headroom on all 10 continuous SLAs. Temporary verification Docker images were cleaned up (`docker rmi -f bmebench-b-bme-257-journalofneu-golgi-an-open-source:verify`).
