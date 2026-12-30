# Role B Blind Independent Grader & Verification Report — `bme-182-neurips-from-heartbeat-to-cardioch` (Round 1)

## 1. Blind Pre-Check & Real-BME-Systems Authenticity
- **Public Manifest & Anonymity**: Verified SHA-256 checksums of all 8 agent-visible files (`instruction.md`, `task.toml`, `environment/*`) match `PUBLIC-HANDOFF.md`. Zero provenance leaks (paper title, authors, venue, DOI, arXiv, GitHub URLs, hostnames, usernames, internal paths, mirror URLs) found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded BLAS/OpenMP defaults (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and runs strictly offline (`allow_internet = false`, CPU-only).
- **Biomedical Systems Authenticity**: Genuine coupled cyber-physical ventricular reconstruction problem combining the upstream PyTorch multiscale wavelet-delay `Encoder` (`ecg_mesh_model.py`) with 12-lead ECG waveform synthesis (`phantom.py`), 3D 192-vertex × 50-frame ventricular kinematic deformation, viscoelastic electrode-carrier relaxation (`c_t = a c_{t-1} + (1 - a) u_t + eps_c`) coupled to immediate probe fixture displacement (`1.25 * beam · u_t`), wrapped phase-encoded displacement tag tracks (`span`), contact faults with non-zero gain bias, AR(1) colored electronics noise, bursts, gaps, persistent channel outages, and clinical/geometric physical invariants.
- **Contract Audit**: `CONTRACT.md` is unambiguous and internally consistent across data types, array shapes, causality, physical limits, high-electrical-load classification, reverse-order replay determinism (`<= 1e-10`), runtime (`<= 570 s`), and memory (`<= 2160 MiB` sum of Linux `VmHWM`).

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
Designed and written completely blind to `solution/` using five files:
- `tests/test.sh`: Harbor 0.28.0 entry script enforcing single-threaded BLAS/OpenMP, isolated temp dir cleanup via `trap cleanup EXIT`, crash-safe output writing to `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/ref_model.py`: Immutable reference copy of `phantom` forward model, `RefEncoder` (`torch.nn.Module`), canonical `phantom.py` SHA-256, canonical `ecg_mesh_model.py` prefix, and exact contract scoring + hard physical invariant checks (`|x| <= 6`, vertex displacement `<= 24 mm`, consecutive-frame step `<= 3.5 mm` with cyclic wrap, strictly positive facet cross-product orientation `dot(C, C_0) > 0`).
- `tests/worker.py`: Persistent isolated Stage 1 (`acquisition.measure`) and Stage 2 (`ecg_mesh_model.Encoder().recover`) child processes communicating over dedicated binary pipes (not stdout), enforcing read-only float64/int64 NumPy inputs, strict output type/shape/finiteness/positivity validation, zero worker stdout, audit hooks blocking `/tests`/`/logs` access, `/workspace` writes, and subprocess spawning, and reporting Linux `/proc/self/status` `VmHWM`.
- `tests/regimes.py`: Strict tick-by-tick online causal generator implementing **6 distinct adversarial biomedical regimes** (`B=32, T=16`, 3,072 beats total) plus **2 interface/edge-case 3-tick stress runs** (`B=2` with an entire missing 12-lead bank and trigger-straddling gaps; `B=6` with 2-lead persistent outages, trigger bursts, and simultaneous mid-run resets) replayed in reverse order (`A, B, B, A`).
- `tests/verify.py`: Orchestrator evaluating **9 hidden families** (`64` mandatory checks total):
  1. `workspace_integrity` (regular files, byte-identical `phantom.py`, preserved `ecg_mesh_model.py` prefix before `    def recover(` ignoring trailing whitespace, no library shadowing, anti-bypass `Encoder.condition` probe match `<= 1e-6`, zero persistent workspace writes)
  2. `regime_1_nominal_coupled` (Standard load: `n_outages=0`, `p_burst=0.05`, `p_fault=0.18`, `sigma=0.039`, `ar=0.30`, `noise=0.45`, `bias=0.25`, `span=[3.5, 4.4]`)
  3. `regime_2_fixture_shock_slow_carrier` (Standard load: `n_outages=1`, strong carrier sensitivity `resp_scale=[2.1, 2.8]`, slow retention `a=[0.78, 0.88]`, frequent independent fixture resets `p_d_break=0.12`, dilated LV `[30, 27, 81]`)
  4. `regime_3_dual_outage_high_load` (**High electrical load**: `n_outages=2` persistent dead leads per rig including lead II, `p_fault=0.25`, `p_burst=0.07`, `sigma=0.038`)
  5. `regime_4_burst_colored_high_load` (**High electrical load**: `n_outages=1`, `p_burst=0.10`, `burst_std=[0.35, 0.55]`, strong AR(1) colored noise `ar=0.44`, `sigma=0.040`)
  6. `regime_5_tight_wrap_broad_mech` (Standard load: tight phase wrapping `span=[2.5, 3.3]`, max broad mechanical outlier rate `p_broad=0.10`, `noise=0.46`, `bias=0.29`, large LV `[30, 28, 82]`)
  7. `regime_6_rhythm_break_high_fault` (Standard load: max contact-fault rate `p_fault=0.28`, non-stationary retention `a=[0.45, 0.85]`, varied lead gains `mv in [0.84, 1.22]`, rhythm resets, small LV `[26, 24, 74]`)
  8. `stress_outages_replay` (`B=2` missing lead bank + trigger gaps, `B=6` outages + mid-run resets, reverse-order replay `max |dx| <= 1e-10`, all physical limits)
  9. `pooled_sla_and_budgets` (6 pooled SLA limits, runtime `<= 570 s`, sum `VmHWM <= 2160 MiB`, zero stdout, zero subprocesses/forbidden accesses)

---

## 3. Mandatory Discrimination Controls (`authoring/.../b-controls/`)
All 6 wrong controls (including native Harbor `nop`, 5 independent wrong controls, and a faithful reproduction of the archived Round-0 winning strategy) were executed against the frozen hidden verifier and scored `0.0`:

| Control | Description | Reward | Checks Passed | Failed Families | Pooled `V` (`<=0.00965`) | Pooled `dV` (`<=0.0105`) | Pooled `D` (`<=1.612`) | Pooled `Pos` (`<=0.220`) | Pooled `Vel` (`<=1.10`) | Pooled `Area` (`<=0.00835`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` (Harbor `nop`) | Untouched starter workspace (`NotImplementedError`) | `0.0` | `5/6` | `1` (fatal) | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Replaces `Encoder` prefix & bypasses `Encoder.condition` | `0.0` | `20/64` | `8/9` | `0.0829` (-759%) | `0.0337` (-221%) | `13.187` (-718%) | `1.2625` (-474%) | `7.088` (-544%) | `0.0482` (-477%) |
| `ctrl3_decoupled_static` | CRLB Stage 1 + ECG-only Stage 2 ignoring `u, c`, faults & tracks | `0.0` | `22/64` | `7/9` | `0.0741` (-668%) | `0.0541` (-415%) | `11.385` (-606%) | `0.9851` (-348%) | `5.336` (-385%) | `0.0373` (-347%) |
| `ctrl4_r0_winning_strategy` | Archived Round-0 strategy (CRLB Stage 1 + fault EM + Kalman `x` + Woodbury offsets, unwrapped, no `u/c`) | `0.0` | `22/64` | `7/9` | `0.0682` (-607%) | `0.0328` (-213%) | `9.918` (-515%) | `1.6960` (-671%) | `7.499` (-582%) | `0.0636` (-662%) |
| `ctrl5_strong_static_carrier` | Strong baseline: CRLB Stage 1 + Joint `(x, u)` EKF + fault EM + Woodbury offsets + broad EM + global 3D unwrap, static `c = u` | `0.0` | `22/64` | `7/9` | `0.0351` (-263%) | `0.0307` (-192%) | `4.831` (-200%) | `0.3343` (-52%) | `2.179` (-98%) | `0.0128` (-54%) |
| `ctrl6_strong_local_unwrap` | Strongest baseline: Full 31-D viscoelastic `(x, u, c)` EKF + fault EM + Woodbury offsets + broad EM + local wrapping, no global 3D unwrap | `0.0` | `32/64` | `7/9` | `0.0141` (-46%) | `0.0156` (-49%) | `2.149` (-33%) | `0.2253` (-2.4%) | `1.245` (-13%) | `0.0085` (-1.8%) |

Every single wrong control fails `0.0` decisively, including both strong baselines (`ctrl5` failing all 6 regimes and all 6 metrics by 52%–263%, and `ctrl6` failing all 6 regimes and all 6 pooled metrics) and the archived Round-0 winning strategy (`ctrl4`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `64/64` passed, `0` Harbor exceptions.
  - Verifier runtime: `58.106 s` (vs `570.0 s` contract budget and `600.0 s` Harbor `verifier.timeout_sec` -> **`10.3×` timeout margin**, well above `>= 4×`).
  - Memory (`VmHWM` sum): `1734.41 MiB <= 2160.0 MiB` (`stage1=555.88 MiB`, `stage2=547.18 MiB`, `scorer=631.35 MiB`).
  - Reverse-order replay determinism: `max|dx_A| = 0.0 <= 1e-10`, `max|dx_B| = 0.0 <= 1e-10`.
  - Worker stdout: `0 B` / `0 B`; audit violations: `[]` / `[]`; child CPU delta: `0.0` / `0.0`; workspace writes: none.
- **Harbor `nop`**: `reward.txt = 0.0`, `5/6` passed (`NotImplementedError` caught cleanly), `0` Harbor exceptions.

### Oracle Pooled & Per-Regime Headroom Table
| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | R1 | R2 | R3 (High) | R4 (High) | R5 | R6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean voltage (`mV`) | `0.00779` | `0.00965` | **+19.2%** | `0.00671` (+32.9%) | `0.00825` (+17.5%) | `0.00858` (+15.5%) | `0.00772` (+23.9%) | `0.00699` (+30.1%) | `0.00852` (+14.8%) |
| Beat-to-beat change (`mV`) | `0.00819` | `0.01050` | **+22.0%** | `0.00703` (+33.7%) | `0.00849` (+19.9%) | `0.00918` (+17.7%) | `0.00819` (+26.5%) | `0.00713` (+32.7%) | `0.00915` (+13.7%) |
| Pairwise delay (`ms`) | `1.32389` | `1.61200` | **+17.9%** | `1.16723` (+30.7%) | `1.29012` (+23.4%) | `1.39819` (+17.0%) | `1.40791` (+16.4%) | `1.27303` (+24.4%) | `1.40688` (+16.5%) |
| Euclidean position (`mm`) | `0.16886` | `0.22000` | **+23.2%** | `0.15790` (+30.3%) | `0.17275` (+23.7%) | `0.16112` (+28.9%) | `0.17395` (+23.2%) | `0.17848` (+21.2%) | `0.16899` (+25.4%) |
| Euclidean velocity (`mm/s`) | `0.85223` | `1.10000` | **+22.5%** | `0.78161` (+31.4%) | `0.88392` (+22.5%) | `0.81814` (+28.2%) | `0.88773` (+22.1%) | `0.88886` (+22.0%) | `0.85316` (+25.2%) |
| Relative area | `0.00638` | `0.00835` | **+23.6%** | `0.00598` (+30.6%) | `0.00627` (+27.3%) | `0.00634` (+26.5%) | `0.00643` (+25.4%) | `0.00642` (+25.5%) | `0.00684` (+20.7%) |

All six binding pooled continuous metrics sit squarely inside the **17.9%–23.6%** oracle headroom sweet spot. Task is ready for Role C.
