# Role B Blind Independent Verifier Report (`bme-271-journalofneu-spec2volcamu-net-a-sp`)

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before designing or writing the hidden verifier, only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `authoring/.../PUBLIC-HANDOFF.md`) were inspected; `solution/` was not read until after the complete hidden verifier had been independently designed, implemented, and tested.

- **Public SHA-256 Hashes**: All 7 files in `PUBLIC-HANDOFF.md` matched their recorded SHA-256 digests exactly.
- **Day-1 Anonymity & Provenance**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Container Configuration**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64` with default root user (required by Harbor Codex), 2 CPUs, 4096 MiB RAM, `gpus = 0`, and `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Verified authentic. `environment/instrument.py` embeds the real upstream PyTorch modules (`MultiScaleConv`, `TimeSelfAttention`, `Spatial.forward_corev0` 4-way selective scan + `selective_scan_fn`) as fixed acquisition/imaging operators (`features`, `maps`, `volumes`), coupled to a genuinely challenging multi-run simultaneous EEG–fMRI inverse + nonlinear load-dependent hemodynamic + directed ring vascular-drainage reconstruction task.
- **Contract Clarity**: `CONTRACT.md` unambiguously defines the AST execution boundary, split persistent processes, read-only NumPy inputs, operator semantics, ring cap-displacement interpolation, Gaussian spectral peak shifts, nonstationary coherent interference, double-Gaussian HRF parameterization, load-dependent vascular gain (`H in {3..8}`, `k in [0.25, 0.52]`), directed ring drainage (`p_r in [0.21, 0.41]`, `j_r in {(r-1)%6, (r+1)%6}`), paired calibration corruptions, exact float64 scoring formulas, and binary pass/fail bounds.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Implemented cleanly from scratch with no separate `tests/Dockerfile` (Harbor 0.28.0 main-container verifier architecture):

| File | Responsibility |
|---|---|
| `tests/test.sh` | Executable Harbor entrypoint (`chmod +x`), enforces 1-thread numerical library env (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=1`), cleans temporary files via `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` or `0.0`). |
| `tests/grade.py` | End-to-end orchestrator enforcing SHA-256 of `instrument.py`, exact enclosing AST check of `model.py`, two persistent split worker processes (`restore` and `calibrate`), interface probes, 6 hidden regimes × 18 subjects (108 subjects), VmHWM memory sum (`<= 2304 MiB`), zero worker stdout, and workspace immutability. |
| `tests/stage_worker.py` | Persistent isolated process per stage communicating over dedicated inherited FDs (`--in-fd`, `--out-fd`) so candidate `stdout` (FD 1) is cleanly monitored; enforces read-only input flags (`write=False`), 30s readiness deadline, 45s read deadline, dtype/shape validation, and `/proc/self/status` `VmHWM` reporting. |
| `tests/cascade_probe.py` | Separate subprocess for Interface Probe 1 `(N, M) = (24, 10)` wrapping `instrument.{features,maps,volumes}` to verify each fixed operator is invoked exactly once within 45s, zero stdout, valid bounds/off-mask zeros, and agreement with split execution within `1e-5` on all 3 arrays. |
| `tests/generator.py` | Deterministic seeded workload generator (`base_seed = 20260711`) producing Interface Probe 1 `(24, 10)`, Interface Probe 2 `(48, 16)` + unrelated distractor `(48, 16)` (verifying determinism `<= 1e-7`), and 6 hidden acquisition regimes × 18 subjects (`N = 144`, `M = 48`), each balanced across the exact 6×3 factorial grid of `H in {3,4,5,6,7,8}` and `k` bands `[0.25,0.34), [0.34,0.43), [0.43,0.52]`. |
| `tests/scoring.py` | Exact float64 implementations of `Source`, `Volume`, `Structure` (3×3×3 zero-padded box SSIM with `1/27` mean, raw-moment variance/covariance, `C1=0.01`, `C2=0.03`), `Active` (linear 90th-percentile cutoff with ties included), and `Quiet` (`|B| <= 0.04`), using strict `<=` bounds with no tolerance. |

### Hidden Verification Families (49 Total Mandatory Cases)

1. **`integrity_and_boundary` (5 cases)**: `instrument_sha256`, `model_ast_boundary`, `persistent_workers_ready`, `cascade_probe_24_10`, `determinism_probe_48_16`.
2. **`R1_large_reseat_and_spectral_drift` (6 cases: validity + 5 metrics)**: Extreme per-run cap shifts `|d| in [0.55, 0.98]` and spectral shifts `|delta| in [0.65, 1.22]`.
3. **`R2_nonstationary_coherent_interference` (6 cases)**: 2–3 overlapping spatio-spectral coherent interference components per run with abrupt within-run variance jumps (`4.5x` burst multiplier).
4. **`R3_dropouts_transients_heteroscedastic` (6 cases)**: Severe full-epoch electrode losses (3–6 electrodes on 78% of epochs), high-energy unmarked transients (`4.5–9.5`), strong heteroscedastic noise (`4.6x` ratio), and large broadband offsets.
5. **`R4_vascular_gain_saturation_shift` (6 cases)**: High-contrast early network load dynamics spanning full `gain in [0.28, 1.00]` with paired-to-query high-load distributional shift.
6. **`R5_convergent_drainage_and_corrupted_calib` (6 cases)**: Strong convergent vascular drainage (`p_r in [0.30, 0.41]`, dual-input hub regions), wide HRF rebounds (`0.14–0.24`), large paired tissue offsets (`std = 0.55`), and frequent regional map corruptions (`11.5%`).
7. **`R6_coupled_multi_stress_adversarial` (6 cases)**: Simultaneous cap/spectral drift, nonstationary interference, heavy dropouts/transients, gain saturation, convergent drainage, and corrupted calibration volumes.
8. **`pooled_sla` (5 cases)**: Pooled arithmetic means across all 6 regimes for `source`, `volume`, `structure`, `active`, `quiet`.
9. **`resource_and_cleanliness` (3 cases)**: `peak_memory_sum` (`VmHWM(parent + restore + calibrate) <= 2304 MiB`), `worker_stdout_clean`, and `workspace_unmodified`.

---

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker -p tasks/bme-271-journalofneu-spec2volcamu-net-a-sp` with `-a oracle` and `-a nop`:

- **Harbor `oracle`**: `reward = 1.0`, `49/49` passed, `0` exceptions, `oracle_verify_sec = 28.12s` (total Harbor job time `43s`; `verifier.timeout_sec = 600.0s` is **21.3×** oracle verify time), peak `VmHWM` sum = `1556.22 MiB` (`<= 2304.0 MiB`: parent `547.71` + restore `518.82` + calibrate `489.70` MiB).
- **Harbor `nop`**: `reward = 0.0`, `6/15` passed (`9` failed, failing probes and aborting cleanly in `4.93s`), `0` exceptions.

### Oracle Pooled & Worst-Regime SLA Headroom Table

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Regime Limit | Worst-Regime Headroom | Worst Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| `source` | `0.162273` | `0.2640` | `+38.5%` | `0.178212` | `0.3060` | `+41.8%` | `R3_dropouts_transients_heteroscedastic` |
| `volume` | `0.144044` | `0.3060` | `+52.9%` | `0.164515` | `0.3470` | `+52.6%` | `R3_dropouts_transients_heteroscedastic` |
| `structure` | `0.137534` | `0.1750` | **`+21.4%`** | `0.152975` | `0.1980` | **`+22.7%`** | `R3_dropouts_transients_heteroscedastic` |
| `active` | `0.094604` | `0.1320` | `+28.3%` | `0.110604` | `0.1490` | `+25.8%` | `R3_dropouts_transients_heteroscedastic` |
| `quiet` | `0.028207` | `0.0465` | `+39.3%` | `0.031252` | `0.0523` | `+40.2%` | `R3_dropouts_transients_heteroscedastic` |

All continuous SLAs achieve `>= 15%` oracle headroom, with the binding continuous axis (`structure`) sitting cleanly inside the `15%–24%` sweet spot (`+21.4%` pooled, `+22.7%` worst regime).

### Oracle Per-Regime Breakdown

| Regime | `source` | `volume` | `structure` | `active` | `quiet` |
|---|---:|---:|---:|---:|---:|
| `R1_large_reseat_and_spectral_drift` | `0.1547` | `0.1315` | `0.1288` | `0.0875` | `0.0276` |
| `R2_nonstationary_coherent_interference` | `0.1744` | `0.1525` | `0.1423` | `0.1053` | `0.0294` |
| `R3_dropouts_transients_heteroscedastic` | `0.1782` | `0.1645` | `0.1530` | `0.1106` | `0.0313` |
| `R4_vascular_gain_saturation_shift` | `0.1503` | `0.1274` | `0.1256` | `0.0781` | `0.0258` |
| `R5_convergent_drainage_and_corrupted_calib` | `0.1460` | `0.1334` | `0.1324` | `0.0790` | `0.0257` |
| `R6_coupled_multi_stress_adversarial` | `0.1701` | `0.1549` | `0.1431` | `0.1072` | `0.0295` |

---

## 4. Discrimination Controls Matrix (All 8 Controls Failed `0.0`)

Private Role B controls are stored under `authoring/bme-271-journalofneu-spec2volcamu-net-a-sp/b-controls/r1_blind/` (never inside `tasks/`). In addition to the 4 required independent controls, Role A's strong/partial controls and the archived Round-0 winning strategy (`a-controls/r0_winner`) were evaluated against the frozen verifier:

| Control | Category | Reward | Pass / Total | Verify Time | Pooled `source` (<=0.264) | Pooled `volume` (<=0.306) | Pooled `structure` (<=0.175) | Pooled `active` (<=0.132) | Pooled `quiet` (<=0.0465) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b-controls/ctrl1_nop` | Untouched starter (`NotImplementedError`) | `0.0` | `6/15` (9 fail) | `3.6s` | N/A | N/A | N/A | N/A | N/A |
| `b-controls/ctrl2_standalone_bypass` | AST + operator bypass (`Reconstruction.forward` bypassed) | `0.0` | `19/49` (30 fail) | `13.1s` | `1.0000` | `1.0000` | `0.5877` | `0.8511` | `0.0000` |
| `b-controls/ctrl3_decoupled_naive` | Nominal OLS + naive diagonal ridge HRF | `0.0` | `14/49` (35 fail) | `15.9s` | `1.2843` | `1.5245` | `0.7429` | `0.7710` | `0.4112` |
| `b-controls/ctrl4_strong_competent_baseline` | Classical grid-search cap/peak + orth-SVD + tissue-offset Huber linear neighbor HRF | `0.0` | `14/49` (35 fail) | `28.9s` | `1.1850` | `1.1986` | `0.6550` | `0.6328` | `0.3144` |
| `a-controls/strong_competent_baseline` | Oracle Stage 1 + empirical-Bayes gain-averaged HRF-prior + neighbor Huber IRLS | `0.0` | `38/49` (11 fail) | `22.9s` | `0.1623` | `0.2902` | **`0.2014`** | **`0.2134`** | `0.0311` |
| `a-controls/per_run_nominal_cap` | Per-run spectral + interference + oracle Stage 2, skipping cap displacement | `0.0` | `20/49` (29 fail) | `27.7s` | **`0.4103`** | **`0.4344`** | **`0.3094`** | **`0.3346`** | **`0.0598`** |
| `a-controls/decoupled_or_static` | Oracle Stage 1 + uncoupled static Stage 2 | `0.0` | `21/49` (28 fail) | `29.2s` | `0.1623` | **`0.7459`** | **`0.4364`** | **`0.4193`** | **`0.0743`** |
| `a-controls/r0_winner` | Archived Round-0 winning rollout (single-run, no cap shift / vascular gain / drainage) | `0.0` | `16/49` (33 fail) | `328.3s` | **`0.4182`** | **`0.7112`** | **`0.4323`** | **`0.5650`** | **`0.0571`** |

Key discrimination takeaways:
- `ctrl2_standalone_bypass` is immediately caught by both `model_ast_boundary` and `cascade_probe_24_10` (0 operator calls) in addition to failing accuracy.
- `a-controls/strong_competent_baseline` — even when paired with oracle-grade Stage 1 (`source = 0.1623`) and an empirical-Bayes gain-averaged + HRF-prior + neighbor-mixed leverage-weighted IRLS Stage 2 — fails `0.0` across **11/49 cases** (failing pooled `structure` and `active`, all 6 regimes on `active`, and 3 regimes on `structure`).
- `a-controls/r0_winner` (the archived Round-0 winning strategy) fails decisively (`0.0`, `33/49` failed), violating all 5 pooled metrics and all 6 hidden regimes.

---

## 5. Hygiene & Verdict

- Temporary Docker verification image `bmebench-b-bme-271-journalofneu-spec2volcamu-net-a-sp:verify` was removed and zero orphaned containers remain.
- All hidden verifier artifacts are cleanly self-contained under `tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/tests/` with zero provenance leaks.
- **Verdict**: `ready_for_c`.
