# Role B Blind Independent Verifier Report (`bme-182-neurips-from-heartbeat-to-cardioch`)

## 1. Pre-Check & Authenticity Audit (Blind Phase)
- **Public file integrity**: All 8 public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/acquisition.py`, `environment/ecg_mesh_model.py`, `environment/phantom.py`, `environment/smoke.py`) verified byte-identical to `PUBLIC-HANDOFF.md` SHA-256 digests.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Base image & user**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64` and retains default `root` user.
- **Real-BME-Systems Authenticity**: Confirmed genuine coupled electromechanical biomedical inverse problem executing through the calibrated PyTorch `Encoder._delay_descriptor_wave_spec` / `_fourier_features` / `condition` wavelet spectral cross-correlation delay encoder and 3D ventricular surface mesh forward model (`phantom.py`), fusing 12-lead ECG waveforms (contact faults, AR(1) colored noise, harmonic baseline drift, wraparound QRS bursts/outages) with sparse directional mechanical tissue tracks (track bias, broad 3.8 mm tracking outliers) under a non-stationary cross-modal spatio-temporal Gauss-Markov process.
- **Contract consistency**: No ambiguity, contradiction, or undocumented tie-break found in `CONTRACT.md`.

## 2. Independent Verifier Architecture (`tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/`)
Designed and frozen strictly from `CONTRACT.md` and `environment/**` prior to inspecting `solution/`:
- `test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), `trap cleanup EXIT`, CPU-only single-thread env vars, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` emission on crash/error.
- `reference_instrument.py`: Immutable clean reference copy of `phantom` and `Encoder` (preventing candidate monkey-patching), workspace integrity verifier (`phantom.py` SHA-256 and `ecg_mesh_model.py` prefix up to `    def recover(`), exact `CONTRACT.md` 6-metric scorer and 4 per-beat physical hard-limit checks (`|x| <= 6`, vertex displacement `<= 24 mm`, cyclic inter-frame step `<= 3.5 mm`, strictly positive facet cross-product orientation `dot(C, C_0) > 0`).
- `worker_stage1.py` & `worker_stage2.py`: Two strictly isolated persistent Python child processes communicating over dedicated binary pipes (`pass_fds`), enforcing that Stage 2 (`Encoder.recover`) receives ONLY `(location, uncertainty, study)` and never raw `trace`, keeping `stdout` strictly reserved for the harness, making input arrays read-only, validating exact shapes/dtypes/finiteness/`uncertainty > 0`, and tracking exact Proportional Set Size (`Pss`) memory.
- `regimes.py` & `run_verifier.py`: Deterministic hidden suite (`MASTER_SEED = 20261230182`, 15 verifier families, 39 mandatory test cases):
  - `integrity_and_boundary` (4 cases): `phantom.py` SHA-256, `ecg_mesh_model.py` prefix, two-process worker launch, reserved stdout, zero persistent workspace writes.
  - `edge_and_determinism` (3 cases): `B=2` smoke-sized study (anti-hardcoded `B=48`), `B=6` extreme outage study (channel II 100% `NaN`, 6 leads `NaN` on beat 2, QRS wraparound `NaN` on beat 4), and reversed-order determinism/anti-cross-study-state canary replay (`max_abs_diff <= 1e-10`).
  - **12 Independent Adversarial Hidden Regimes** (24 cases: per-regime physical hard limits + per-regime 6-metric accuracy limits across 4 independent studies × `B=48` beats each = 48 studies / 2,304 beats):
    1. `r01_nominal_coupled`: Baseline coupled electromechanical regime (`sigma` 0.038–0.045, `ar` 0.25–0.38, `p_fault` 0.18–0.22, `noise` 0.42–0.48, `bias` 0.24–0.30).
    2. `r02_high_contact_faults`: Elevated contact fault prevalence (`p_fault` 0.28–0.33, testing joint 4-component mixture & `[-0.20, -0.20]` gain bias).
    3. `r03_colored_ar_noise`: Strongly colored AR(1) electronics noise (`ar` 0.54–0.62, `sigma` 0.044–0.050).
    4. `r04_wrap_qrs_bursts_nans`: High-frequency short contiguous `NaN` intervals and broadband noise bursts (`0.35–0.58 mV`) crossing index 0 mod 600.
    5. `r05_channel_outages_ref_ii`: Persistent 2-channel full-study outages including reference channel II (`index 1`) in half the studies + 4% lead-beat dropouts.
    6. `r06_abrupt_rhythm_breaks`: 8 sharp rhythm transitions per study (`rho` dropping to `0.00–0.22`).
    7. `r07_strong_track_bias_outliers`: Elevated mechanical track bias (`0.42–0.52 mm`) + elevated 3.8 mm tracking outlier rate (`10–13%`).
    8. `r08_strong_cross_modal_cov`: Strong off-diagonal electrical-reserve covariance (`corr_er = 0.72`) with higher mechanical point noise (`0.48–0.56 mm`).
    9. `r09_anisotropic_geo_tp_shift`: Shifted T-wave centers (`tp` 148–206), wide heterogeneous lead gains (`mv` 0.68–1.42), and anisotropic LV radii.
    10. `r10_oblique_sparse_tracks`: Early-onset + mid-systole + late-relaxation frame clusters with strongly oblique 3D beams.
    11. `r11_electrical_compound`: Simultaneous high faults (20–24%), colored noise (`ar` 0.42–0.48), 1 full channel outage, wraparound bursts/NaNs, and lead-beat dropouts.
    12. `r12_multimodal_compound`: Simultaneous rhythm breaks (5 drops), contact faults (20–24%), colored noise (`ar` 0.40–0.48), wraparound bursts/NaNs, elevated track bias (`0.32–0.40 mm`), and 3.8 mm tracking outliers (`8–11%`).
  - `pooled_sla_and_resources` (8 cases): 6 unweighted pooled SLA metrics across the 12 regimes, wall-clock budget (`<= 570 s`), and total peak PSS memory budget (`<= 3072 MiB`).

## 3. Discrimination Controls & Native Harbor 0.28.0 Results

All 5 private wrong controls (in `authoring/.../b-controls/`) and native Harbor `nop` failed `0.0`, while native Harbor `oracle` passed `39/39` (`1.0`) with `0` exceptions:

| Candidate | Reward | Cases | Families Failed | Verify Time | `voltage_mv` (`<=0.0061`) | `delay_d01_ms` (`<=0.405`) | `delay_d2_ms` (`<=2.215`) | `pos_mm` (`<=0.252`) | `vel_mm_s` (`<=1.168`) | `rel_area` (`<=0.00938`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **39/39** | **0/15** | **61.40s** | **0.00496** | **0.30005** | **1.87083** | **0.18531** | **0.88737** | **0.00703** |
| Harbor `nop` | 0.0 | 6/22 | 14/15 | 19.62s | N/A | N/A | N/A | N/A | N/A | N/A |
| `c1_nop` | 0.0 | 6/22 | 14/15 | 15.35s | N/A | N/A | N/A | N/A | N/A | N/A |
| `c2_standalone_bypass` | 0.0 | 21/39 | 13/15 | 29.38s | 0.08902 | 8.11032 | 20.10364 | 1.25149 | 7.18002 | 0.04789 |
| `c3_decoupled_static_naive` | 0.0 | 21/39 | 13/15 | 33.42s | 0.04587 | 3.81271 | 9.41723 | 0.97543 | 4.57405 | 0.03656 |
| `c4_strong_competent_baseline` | 0.0 | 21/39 | 13/15 | 104.82s | 0.01969 | 1.83589 | 4.75344 | 0.32795 | 1.81731 | 0.01255 |
| `c5_strong_ar1_nonstat_baseline` | 0.0 | 21/39 | 13/15 | 158.97s | 0.01876 | 1.73784 | 4.59739 | 0.31835 | 1.76377 | 0.01219 |

- `c4_strong_competent_baseline` implements exact 4-basis baseline projection, exact `phantom.pulse` template Gauss-Newton with Huber burst downweighting, Huber IRLS spatial regression, stationary smoothing, and nonlinear Gauss-Newton Huber on `phantom.tracks`, yet fails all 6 pooled SLAs and all 12 accuracy regimes (`21/39`, `0.0`).
- `c5_strong_ar1_nonstat_baseline` further upgrades to exact AR(1) Cholesky whitening and exact non-stationary `rho[i]` smoothing, yet still fails all 6 pooled SLAs and all 12 accuracy regimes (`21/39`, `0.0`) because it lacks the coupled joint-4 asymmetric contact-fault mixture, full 5×5 cross-modal `cov` smoothing, 8-point track-bias block covariance, and joint electromechanical feedback.

## 4. Oracle Headroom, Determinism & Resource Summary

| Continuous SLA | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `voltage_mv` | 0.00496 | 0.00610 | **18.77%** | 0.00650 (`r11_electrical_compound`) | 0.00780 | **16.63%** |
| `delay_d01_ms` | 0.30005 | 0.40500 | **25.91%** | 0.39623 (`r11_electrical_compound`) | 0.51100 | **22.46%** |
| `delay_d2_ms` | 1.87083 | 2.21500 | **15.54%** | 2.37812 (`r03_colored_ar_noise`) | 2.84000 | **16.26%** |
| `pos_mm` | 0.18531 | 0.25200 | **26.46%** | 0.20127 (`r12_multimodal_compound`) | 0.28200 | **28.63%** |
| `vel_mm_s` | 0.88737 | 1.16800 | **24.03%** | 1.00533 (`r03_colored_ar_noise`) | 1.29000 | **22.07%** |
| `rel_area` | 0.00703 | 0.00938 | **25.08%** | 0.00764 (`r12_multimodal_compound`) | 0.01055 | **27.60%** |

- **Timeout headroom**: `verifier.timeout_sec = 600.0 s` vs `oracle_verify_sec = 61.40 s` (**9.77×** safety factor, well above `>= 4×`).
- **Memory footprint**: Total peak PSS across grader + Stage-1 + Stage-2 workers = `1887.95 MiB` (`<= 3072.0 MiB` limit, 38.5% headroom).
- **Determinism & isolation**: Reversed-order canary replay after all 48 studies yielded `max_abs_diff = 0.0` on both canaries, zero stdout violations, and zero workspace file mutations.
- **Docker hygiene**: Temporary verification image `bmebench-b-bme-182-neurips-from-heartbeat-to-cardioch:verify` removed; all containers run with `--rm`.

**Verdict**: `ready_for_c`.
