# BME-Bench v1.0 — Role B Blind Independent Verifier Report (Round 1)

- **Task ID**: `bme-231-naturecomput-a-computational-appro`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`gpus = 0`, 2 CPU threads, 4096 MiB container)
- **Round**: Round 1 (Blind independent verifier rebuilt & frozen prior to any inspection of `solution/`)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

1. **Day-1 Anonymity & Provenance Hygiene**:
   - Verified `instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/column.py`, `environment/network.py`, `environment/smoke.py`, and all files in `tests/` contain zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
   - Verified all 7 SHA-256 digests in `PUBLIC-HANDOFF.md` match the workspace/task files bit-for-bit.
   - Verified `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` and keeps the default `root` user.
   - Verified canonical immutable prefix of `environment/column.py` is exactly `2660` bytes through `return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW` (`SHA-256 = ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6`).
2. **Real-BME-Systems Authenticity**:
   - Genuine biophysical cortical-column mean-field inverse problem + delayed structural-connectome replay (`N = 68` regions, real `68x68` tract weights and lengths, Tsodyks-Markram conserved synaptic resource `(X, Y, D)` depletion and recovery, cross-epoch `0.82/0.18` adaptation carryover, paired time-varying spatial leakage, linear drift + heavy-tailed outlier recording noise, spatially correlated 5-field Gaussian prior including latent source gain `g_n`, and sham vs. repeated focal stimulation evoked responses).
3. **Contract Clarity**:
   - `environment/CONTRACT.md` specifies exact shapes, dtypes, boundary carryover rules, resource conservation dynamics, observation law, delayed emission semantics, reconstruction tolerance (`2e-7 * (1 + |ref|)`), mandatory probes, and 25 unrounded inclusive ceilings without ambiguity or contradiction.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

All hidden verifier components were independently implemented and frozen with fresh blind RNG seeds (`SEED_MAIN = 472931`, `SEED_SHIFT = 715209`, `SEED_EDGE = 839417`) — distinct from any calibration seeds — before executing any oracle or control:

- `tests/test.sh`: Sets `OPENBLAS/OMP/MKL/TORCH/NUMEXPR/VECLIB` thread caps to `2`, temporarily restricts `/tests` and `/workspace` to mode `0700` while unprivileged `nobody` workers execute (restoring modes and removing temp dirs in `trap cleanup EXIT`), enforces clean failure fallback to `reward.txt = 0.0` + `results.json`.
- `tests/worker_runner.py`: Isolated unprivileged (`nobody`) subprocess runner with `/tests` and `/workspace` stripped from `sys.path`, read-only SHA-256 input verification before and after both `identify` and `replay`, `column.advance` wrapping installed after importing `column` and before importing `network`, anti-tampering check (`column.advance is wrapped_advance`), stdout emptiness check, plain `np.ndarray` checks, and `ru_maxrss` peak RSS reporting.
- `tests/phantom.py`: Independent exact forward biophysical simulator (checking exact conservation `|X + Y + D - 1| <= 1e-12`) and blind cohort/edge generator.
- `tests/verify_blind.py`: Runs **39 mandatory hidden checks across 9 distinct families**:

| Family | Checks | What is Verified |
|---|---:|---|
| `F0_integrity` | 3 | Regular non-symlink `column.py` & `network.py`, `1..524288` B size, exact 2660-byte canonical `advance` prefix SHA-256 |
| `F0_antibypass` | 4 | `+0.08 Hz` counterfactual shift inside `column.advance` in both stages: valid runs + call counts (`>= 1`, `>= L`), base replay exact match, `max\|theta_pert - theta_base\| > 5e-3`, shifted replay exact match (`<= 2e-7(1+\|ref\|)`) & divergence from unshifted replay (`> 1e-3`) |
| `F0_edge_determinism` | 4 | Fresh-process determinism (`<= 1e-12`), identical-arm symmetry (`<= 1e-12`), exact replay consistency on adversarial edge batch (disconnected region, `lag=1` & `lag=31 > L=19`, 100%-missing epoch, singular `leak=0.5` pair, boundary `leak=0.0/1.0`, negative rectified conditioning & arm drives, weak/strong drift `[0.1, 3.0, 1.0, 1.0]`) |
| `F0_main_contract_physics` | 3 | Main `B=384` cohort contract/bounds/nonnegativity/read-only/stdout/advance-counts, worker wall `<= 540s` & combined RSS `< 3072 MiB`, exact `384x68x2x120x3` replay reconstruction (`<= 2e-7(1+\|ref\|)`) |
| `rest` | 5 | 96 subjects: `decay`, `adaptation`, `tonic`, `population`, `evoked` |
| `adaptation` | 5 | 96 subjects (elevated adaptation): 5 SLA ceilings |
| `inhibitory` | 5 | 96 subjects (prolonged inhibition): 5 SLA ceilings |
| `fast_excitation` | 5 | 96 subjects (fast excitation): 5 SLA ceilings |
| `pooled` | 5 | Unweighted mean across all 4 regimes (384 subjects): 5 SLA ceilings |

---

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker -a oracle` and `-a nop` (`0` Harbor exceptions on both runs):

- **`oracle`**: `reward = 1.0`, **39/39 passed**, Harbor verifier wall time **`35.93 s`** (`verifier.timeout_sec = 600.0 s` -> **16.7×** margin), main worker wall time `30.61 s` (`identify = 26.88 s`, `replay = 3.29 s`), combined peak RSS `1157.2 MiB` (`child = 537.0 MiB` vs. `3072 MiB` limit).
  - Exact reconstruction error: `max_rel = 1.842e-12` (vs. `2e-7` tolerance).
  - Cross-process determinism: `det_th = 0.0`, `det_out = 0.0`; identical-arm symmetry: `0.0`.
  - Anti-bypass counterfactual sensitivity: `max|theta_pert - theta_base| = 4.4516` (`> 5e-3`), `diff_vs_unpert = 2.682` (`> 1e-3`).
- **`nop`**: `reward = 0.0`, **4/39 passed (35 failed)**, Harbor verifier wall time `1.76 s`.

### Oracle Loss vs. Contract Ceilings on Blind Seed `472931`

| Regime | Decay (val / cap / hr) | Adaptation (val / cap / hr) | Tonic (val / cap / hr) | Population (val / cap / hr) | Evoked (val / cap / hr) |
|---|---|---|---|---|---|
| `rest` | 0.5950 / 0.755 (**21.2%**) | 0.6158 / 0.783 (**21.4%**) | 0.5743 / 0.723 (**20.6%**) | 1.1143 / 1.395 (**20.1%**) | 1.4294 / 1.775 (**19.5%**) |
| `adaptation` | 0.5690 / 0.722 (**21.2%**) | 0.6413 / 0.846 (**24.2%**) | 0.5479 / 0.695 (**21.2%**) | 0.7047 / 0.905 (**22.1%**) | 0.8323 / 1.080 (**22.9%**) |
| `inhibitory` | 0.6150 / 0.755 (**18.5%**) | 0.6943 / 0.880 (**21.1%**) | 0.6245 / 0.783 (**20.2%**) | 1.1025 / 1.391 (**20.7%**) | 1.3415 / 1.695 (**20.9%**) |
| `fast_excitation` | 0.5544 / 0.728 (**23.8%**) | 0.6266 / 0.792 (**20.9%**) | 0.5736 / 0.742 (**22.7%**) | 1.0586 / 1.340 (**21.0%**) | 1.4242 / 1.815 (**21.5%**) |
| **`pooled`** | **0.5834 / 0.720 (19.0%)** | **0.6445 / 0.805 (19.9%)** | **0.5801 / 0.715 (18.9%)** | **0.9950 / 1.225 (18.8%)** | **1.2569 / 1.555 (19.2%)** |

- **Minimum headroom across all 25 continuous SLA axes**: **`18.54%`** (`inhibitory_decay`); **maximum**: **`24.19%`** (`adaptation_adaptation`) — solidly within the fair `15%–24%` calibration band.

---

## 4. Independent Wrong-Control Discrimination Matrix (8/8 Failed `0.0`)

All 8 private controls in `authoring/.../b-controls/r1/` were executed inside Docker (`--cpus=2 --memory=4096m --network none`, 2 BLAS/OMP threads) against the frozen blind verifier:

| Control | Description | Reward | Pass / Total | F0 Pass | Pooled (Dec / Adp / Ton / Pop / Evk) | Primary Failure Mode |
|---|---|---:|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 4 / 39 | 4 / 14 | N/A | `NotImplementedError` |
| `ctrl2_standalone_bypass` | Inline shadow `_shadow_advance` + dummy calls spoofing call counts | **0.0** | 12 / 39 | 12 / 14 | 1.981 / 2.020 / 1.980 / 2.821 / 2.616 | Caught by `F0_antibypass` (`th_shift=0.0`, `diff_vs_unpert=0.0`) + 0/25 SLA |
| `ctrl3_decoupled_static_naive` | Exact replay; decoupled per-region GN ignoring depletion, leak, drift, outliers, gain, spatial prior | **0.0** | 14 / 39 | 14 / 14 | 2.513 / 2.635 / 2.598 / 3.212 / 2.651 | 0/25 SLA ceilings passed |
| `ctrl4_strong_per_pair_huber_2step` | Exact replay + depletion + paired leak + GLS drift + Huber IRLS + per-pair LM + 2-step spatial shrinkage (`g=1`) | **0.0** | 14 / 39 | 14 / 14 | 1.392 / 1.446 / 1.274 / 2.077 / 2.101 | 0/25 SLA ceilings passed (fails all 5 regimes & 5 axes) |
| `ctrl5_strong_joint_fixed_gain` | Exact replay + depletion + paired leak + GLS drift + exact 2-comp mixture EM + **full 68-region joint spatial MAP** (`g=1`) | **0.0** | 14 / 39 | 14 / 14 | 1.341 / 1.375 / 1.313 / 1.974 / 2.008 | 0/25 SLA ceilings passed (proves latent gain `g_n` coupling is binding) |
| `ctrl6_archived_r0_winner` | Verbatim archived Round 0 `gpt-6.2-sol medium` winning submission | **0.0** | 10 / 39 | 10 / 14 | 1.957 / 2.223 / 1.896 / 4.026 / 3.179 | Fails all 4 replay consistency checks (`max_rel=197.3`) + 0/25 SLA |
| `ctrl7_r0_reconnected` | Archived Round 0 estimator paired with exact Round 1 forward/replay | **0.0** | 14 / 39 | 14 / 14 | 1.957 / 2.223 / 1.896 / 2.869 / 2.574 | 0/25 SLA ceilings passed (proves Round 0 estimator fails Round 1) |
| `ctrl8_strong_5field_per_pair_2step` | Ultra-strong bug-free **5-field (incl. `g_n`)** per-pair exact-depletion + paired-leak + GLS-drift + exact-mixture-EM + 2-step Wiener spatial shrinkage | **0.0** | 14 / 39 | 14 / 14 | 0.986 / 1.112 / 0.995 / 1.522 / 1.696 | 0/25 SLA ceilings passed (proves joint 68-region coupled spatial MAP is binding) |

Even `ctrl8_strong_5field_per_pair_2step` (the strongest non-joint classical baseline, passing 14/14 physics/contract/determinism/antibypass checks in 22.1s) exceeds every single one of the 25 ceilings (`pooled` 0.986–1.696 vs. caps 0.720–1.555 and oracle 0.583–1.257). Both the verbatim Round 0 winner (`ctrl6`) and its Round 1-reconnected estimator (`ctrl7`) fail cleanly with `0.0`.

---

## 5. Docker Hygiene Confirmation

- Temporary Role B image `bmebench-b-bme-231-naturecomput-a-computational-appro:verify` removed (`docker rmi -f`).
- Verified zero lingering `sql-b231*` containers (`docker ps -a`).
- Verified `tasks/bme-231-naturecomput-a-computational-appro/tests/` contains only the clean verifier suite (`test.sh`, `verify_blind.py`, `phantom.py`, `worker_runner.py`, `weights.txt`, `tract_lengths.txt`).
