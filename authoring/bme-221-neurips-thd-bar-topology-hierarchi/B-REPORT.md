# Role B Blind Independent Verifier Report — `bme-221-neurips-thd-bar-topology-hierarchi`

## 1. Blind Pre-Check & Authenticity Audit

- **Strict Blind Independence**: Designed and froze the complete hidden verifier (`tests/test.sh` and `tests/evaluate.py`) plus our independent exact Bayes-optimal reference solver strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 8 public file SHA-256 digests match `PUBLIC-HANDOFF.md`; confirmed zero paper titles, author names, venue names, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, archives, or symlinks in `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Docker & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` with default `root` user and CPU-thread hygiene (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Authentic streaming multichannel 10-20 scalp EEG reconstruction over the upstream 5-scale multiresolution quantizer (`NormMSVectorQuantizer`, `Phi` center-tap residual refinement, `ms_ch_dict` 1→3→12→36→90 anatomical hierarchy, `standard_1020`, `decode`, `regional`). All equations, physical invariants, and scoring definitions in `CONTRACT.md` are unambiguous and physically consistent.

---

## 2. Independent Hidden Verifier Design (`tests/test.sh`, `tests/evaluate.py`)

Harbor 0.28.0 main-container verifier (`30` mandatory hidden cases across `8` hidden families). The evaluator embeds its own clean reference copy of the 10-20 cap geometry and `Phi`/`decode`/`regional` receiver (never trusting workspace copies or pre-computed files), clones every input frame before calling `NormMSVectorQuantizer`, cleans up temporary files via `trap cleanup EXIT`, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff `30/30` pass, else `0.0`).

| Family | Cases | Coverage |
|---|---:|---|
| `F1_integrity_and_antibypass` | 6 | Exact SHA-256 of `model/__init__.py`, `model/standard_1020_chorder.py`, and fixed prefix of `model/norm_ms_quantizer.py` through `    # Editable streaming encoder\n`; `nn.Module` zero-arg instantiation; empty stdout during `forward`; dynamic sensitivity to unseen inputs and channel arrival-order permutation invariance (`<= 1e-7`). |
| `F2_edge_cases_and_physical_invariants` | 3 | `M = 0` complete blackout at `t = 0` and mid-stream; `M = 1` single electrode + `M = 90` reversed full cap with extreme contact noise `sigma in [0.3, 25.0]`; near-Nyquist band frequencies (`81, 89, 97` Hz) + strongly rotated `Phi` kernels. All contract physical checks (`float64`, finite, simplex `P`, `A in [0, 100]`, Jensen lower bound `||D|| - 1e-6 <= A`, triangle upper bound `A <= sum_s E_P[||e_s||] + 1e-6`). |
| `F3_causality_determinism_and_state_reset` | 3 | Strict zero-lookahead causality (shared prefix `t=0..2`, divergent suffix `t=3..5` with in-place mutation of returned arrays); repeat determinism across fresh instances (`<= 1e-12`); state reset verified against an isolated fresh Python subprocess (`<= 1e-12`). |
| `F4_regimes_clinical_outages` | 3 | `R01_nominal_clinical_drift`, `R02_rolling_zone_blackouts`, `R10_burst_multi_packet_outage` (5 recordings each, `22–24` packets/recording, per-packet physical checks + 5 per-regime ceilings). |
| `F5_regimes_pickup_and_contact` | 3 | `R03_severe_pickup_interference`, `R04_heterogeneous_contact_noise`, `R11_tilted_pickup_asymmetric` (5 recordings each, `22` packets/recording). |
| `F6_regimes_nonstationary_telemetry` | 3 | `R05_frequency_band_hopping`, `R06_nonstationary_transitions`, `R07_rapid_pickup_and_blackout` (5 recordings each, `22–24` packets/recording, including `M=0` full-cap blackout packet). |
| `F7_regimes_amplitude_and_combined_stress` | 3 | `R08_antiphase_amplitude_stress`, `R09_coupled_refinement_kernels`, `R12_combined_full_stress` (5 recordings each, `22–26` packets/recording, combining varying bank, varying transitions, tilted pickup, heterogeneous `sigma`, and `M=0` blackout). |
| `F8_pooled_sla_and_resource_budget` | 6 | All 5 pooled SLA ceilings (unrounded float64, inclusive `<=`) plus peak RSS memory budget `<= 3072 MiB`. |

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls + Independent Reference)

All controls were executed in isolated 2-CPU containers through the frozen `/tests/test.sh` (private control scripts kept in `authoring/.../b-controls/`).

| Candidate | Description | Reward | Cases Passed | Failed Pooled Axes | Failed Regimes | Runtime |
|---|---|---:|---:|---|---:|---:|
| `independent_exact_bayes` | Role B independent exact joint 1875-state spatio-temporal + 5-scale tree BP + exact `E[||C||]` | **1.0** | **30/30** | None | 0/12 | 50.13s |
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 4/6 | Runtime exception (caught cleanly) | — | 0.02s |
| `ctrl2_standalone_bypass` | Compilable uniform bypass ignoring hierarchy, pickup, and dynamics | **0.0** | 12/30 | All 5 (`WF`, `LC`, `AMP`, `TB`, `OB`) + `F1` sensitivity | 12/12 | 13.48s |
| `ctrl3_decoupled_myopic_spatial` | Exact 5-scale spatial tree BP + exact pickup + exact `A`, resets temporal state per frame | **0.0** | 15/30 | 3 (`WF=22.63`, `AMP=11.16`, `OB=0.800`) | 12/12 | 48.99s |
| `ctrl4_decoupled_no_pickup` | Exact 5-scale spatial tree BP + exact `(r, z)` temporal tracking + exact `A`, averages out pickup | **0.0** | 17/30 | 4 (`WF=22.02`, `AMP=12.53`, `TB=0.486`, `OB=0.323`) | 9/12 | 66.73s |
| `ctrl5_strong_competent_fact_mapu` | **Strong competent baseline A**: exact 5-scale spatial tree BP + factorized temporal tracking + MAP pickup subtraction + Jensen `||D||` | **0.0** | 19/30 | 3 (`WF=18.53`, `AMP=11.95`, `OB=0.240`) | 8/12 (5 families) | 33.28s |
| `ctrl6_strong_competent_meanfield` | **Strong competent baseline B**: 8-iter coordinate-ascent mean-field VI over all 142 nodes + pickup + temporal tracking + variance-corrected `A` | **0.0** | 13/30 | All 5 (`WF=31.33`, `LC=10.21`, `AMP=15.85`, `TB=0.576`, `OB=0.716`) | 12/12 (5 families) | 35.17s |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

Executed natively via `harbor run -e docker -a oracle` and `harbor run -e docker -a nop`:

- **Harbor `oracle`**: `reward.txt = 1.0`, `30/30` passed, `0` Harbor exceptions, verifier elapsed **`26.185s`** (`verifier.timeout_sec = 600.0` → **`22.9×`** safety factor, well above `>= 4×`), peak RSS **`554.8 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `4/6` passed (`2` failed on `NotImplementedError`), `0` Harbor exceptions, verifier elapsed `0.016s`.
- **Exact Mathematical Agreement**: Role A's `oracle` and Role B's blindly implemented `independent_exact_bayes` match to 6 decimal places on every pooled and per-regime metric!

### Pooled SLA Headroom (Harbor `oracle` vs `CONTRACT.md` Ceilings)

| Metric | Harbor Oracle | Role B Exact Ref | Strong Baseline (`ctrl5`) | Pooled Ceiling | Oracle Headroom |
|---|---:|---:|---:|---:|---:|
| Waveform (µV²) | `14.626930` | `14.626930` | `18.531600` (FAIL) | `18.150` | **19.41%** |
| Local contrast (µV²) | `7.324183` | `7.324183` | `7.75` (PASS) | `9.420` | **22.25%** |
| Rhythm amplitude (µV²) | `8.523655` | `8.523655` | `11.945071` (FAIL) | `10.840` | **21.37%** |
| Token Brier | `0.379124` | `0.379124` | `0.404` (PASS) | `0.460` | **17.58%** |
| Zone outage Brier | `0.148390` | `0.148390` | `0.239792` (FAIL) | `0.187` | **20.65%** |

### Worst-Case Per-Regime Oracle Headroom (across all 12 regimes)

| Metric | Worst Regime Value (Regime) | Regime Ceiling | Min Regime Headroom |
|---|---|---:|---:|
| Waveform (µV²) | `17.397` (`R07_rapid_pickup_and_blackout`) | `21.950` | **20.74%** |
| Local contrast (µV²) | `7.676` (`R11_tilted_pickup_asymmetric`) | `11.150` | **31.16%** |
| Rhythm amplitude (µV²) | `9.405` (`R07_rapid_pickup_and_blackout`) | `12.500` | **24.76%** |
| Token Brier | `0.396` (`R04_heterogeneous_contact_noise`) | `0.534` | **25.84%** |
| Zone outage Brier | `0.171` (`R12_combined_full_stress`) | `0.231` | **25.97%** |

All 5 pooled headrooms sit squarely in the `17.6%–22.3%` sweet spot (`15%–24%`), and all 60 per-regime checks have `>= 20.7%` headroom.

---

## 5. Verdict

**`ready_for_c`** — Independent hidden verifier frozen, all 6 wrong/strong-competent controls fail `0.0`, native Harbor 0.28.0 `oracle = 1.0` and `nop = 0.0` with `0` exceptions, `22.9×` timeout margin, and clean Docker/workspace hygiene.
