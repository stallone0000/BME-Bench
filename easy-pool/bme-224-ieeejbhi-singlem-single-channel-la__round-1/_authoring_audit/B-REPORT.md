# Role B Blind Independent Verifier & Discrimination Report (Round 1)

- **Task ID**: `bme-224-ieeejbhi-singlem-single-channel-la` (`T01_BSP`, stack: `neuro-signal`)
- **Status**: `ready_for_c`
- **Harbor 0.28.0 Native Baselines**: `oracle = 1.0` (`66/66` cases, `0` exceptions, `94.86 s` verify time vs `600.0 s` timeout = `6.32x`), `nop = 0.0` (`6/7` cases, `0` exceptions)
- **Wrong Controls Failed**: `10 / 10` (`reward = 0.0`, including Round-0 archived winning strategy exact & budget-trimmed, standalone bypass, decoupled static LP95, strong competent discrete-offset + LP95 + Adam, naive-median + Gauss-Newton, and 3 stopband-fault-aware partial ablations)

---

## 1. Pre-Check & Authenticity Audit (Blind)

Before reading `solution/` or any Round-0 verifier code, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited:
1. **SHA-256 Integrity**: All 10 agent-visible files matched `PUBLIC-HANDOFF.md` byte-for-byte.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Full regex scan across `instruction.md`, `task.toml`, `environment/**`, and the newly authored `tests/**` returned zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. The required MIT organizational notice in `LICENSE` remains intact.
3. **Container & GPU Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, pins 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), preserves default `root` user for Harbor 0.28.0 Codex auth injection, and `docker-compose.yaml` reserves 1 NVIDIA GB10 GPU.
4. **Real-BME-Systems Authenticity**: Authentic single-channel scalp EEG telemetry systems problem coupling a real pretrained 12-layer CNN+Transformer EEG foundation encoder (`weights.bin`, 13.09 MB raw float32) across two staggered receiver analysis grids (375 ms / 48 samples apart), unlabeled intermittent piecewise-constant digital acquisition offsets (`±16, ±32, ±48 µV`, 0–6 disjoint runs of 1–24 samples separated by `>= 28` clean guard samples), a strict 164-slot DCT-II int16 wire format (`|y| <= 100 µV`), and six coupled distortion criteria (`W, H, L, T, R0, R48`) across 6 clinical/physical EEG regimes under a `2B..448B` forward-view budget.
5. **Contract Clarity**: `CONTRACT.md` is unambiguous and internally consistent across observation model, receiver semantics, forward-view accounting, wire format, distortion definitions, and per-regime limits.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

The blind independent verifier in `tasks/bme-224-ieeejbhi-singlem-single-channel-la/tests/` consists of four clean files (`test.sh`, `grade.py`, `runner.py`, `workload.py`):
- **Process Isolation**: `grade.py` validates immutable file prefixes and unchanged shipped files in `/workspace`, copies ONLY candidate `model.py`, candidate `adapter.py`, and pristine `weights.bin` into an ephemeral `mktemp` workdir, and executes the candidate in a dedicated subprocess (`runner.py`, timeout `480 s`, `trap cleanup EXIT`). Scoring runs exclusively in the untainted parent process using a self-contained pristine CUDA reference encoder loaded directly from `weights.bin`.
- **Anti-Bypass & State Accounting**: `runner.py` attaches forward hooks to `adapter.model`, `adapter.model.cnn`, and `adapter.model.TransformerEncoder`, wraps `EEGEncoder.receive` to count CUDA float32 rows routed through the supplied model, guards `EEGEncoder.__init__` / `BandFeat.forward` / `TransformerEncoder.forward` against shadow-model instantiation, checks input non-mutation on every call, verifies bit-exact parameter invariance, eval mode, frozen weights, `mask_prob == 0.0`, deterministic PyTorch settings, and enforces `ru_maxrss <= 3 GiB` and `torch.cuda.max_memory_reserved() <= 2 GiB`.
- **11 Distinct Hidden Verification Families (66 Total Mandatory Cases)**:
  1. `static_integrity_and_contract` (6 cases): Byte-exact immutable prefixes for `model.py` (12,357 B) and `adapter.py` (2,737 B), plus SHA-256 checks for `LICENSE`, `CONTRACT.md`, `smoke.py`, and `weights.bin`.
  2. `receiver_probe_and_autograd` (4 cases): 7-row CUDA float32 probe before packing (alpha, low-amplitude 1.4 µV, near-bound 97.5 µV, broadband fast, spike-wave, slow-wave + blink, and a row carrying an active `+48 µV` 12-sample digital offset to verify `receive` performs zero acquisition correction); validates output and VJP against supplied cotangent in `[-1, 1]` within `2e-5 + 1e-4 * |ref|`, non-mutation, and `>= 14` hooked views.
  3. `interface_wire_and_boundary` (4 cases): Pre-quality `B=1` (low-amplitude trace with `-32 µV` fault) and two permuted `B=4` fault-free calls (low-amplitude 1.8 µV, near-bound 97.8 µV, sharp spike-wave, rhythmic alpha/beta; permutation `[2, 0, 3, 1]`); verifies int16 wire format, `<= 164` nonzero slots, decoded `|y| <= 100 µV`, and permutation invariance `|a - b| / max(a, b, 0.05) <= 0.15` on all 6 metrics.
  4. `execution_accounting_and_resources` (10 cases): Subprocess completion, wire/bounds on both 192-row quality batches, per-call `receive >= B` and `2B <= views <= 448B` with exact `cnn_tokens == 4 * views` and `tx_views == views` across all 5 `pack` calls, frozen model & precision integrity, and RSS/CUDA/runtime ceilings.
  5. `quality_pooled_384` (6 cases): Pooled `W, H, L, T, R0, R48` over all 384 quality traces across two independently shuffled stratified 192-row batches.
  6. `regime_0_rhythms` (6 cases, 64 traces): Occipital alpha + sensorimotor mu/beta ERD/ERS with shifting fault prevalence (`0–5` runs, lengths `1–22`).
  7. `regime_1_sleep` (6 cases, 64 traces): N2 sleep spindles/K-complexes + N3 slow-wave sleep (`0–6` runs, lengths `1–24`).
  8. `regime_2_fast` (6 cases, 64 traces): Cross-frequency phase-amplitude coupling + broadband beta/gamma (`0–6` runs, lengths `1–20`, elevated `±16 µV` prevalence).
  9. `regime_3_evoked` (6 cases, 64 traces): Multiphasic ERPs + epileptiform spike-and-slow-wave complexes (`0–6` runs, lengths `1–20`).
  10. `regime_4_switches_blinks` (6 cases, 64 traces): Abrupt stimulus/state switches + broad residual ocular blink excursions (`0–6` runs, lengths `1–24`).
  11. `regime_5_muscle_contact` (6 cases, 64 traces): Nonstationary EMG muscle bursts + pre-conditioning RC electrode-contact pop/decay artifacts (`0–6` runs, lengths `1–24`).

---

## 3. Discrimination Wrong-Control Matrix (All Executed on Final Frozen `tests/`)

All control harnesses are stored privately in `authoring/bme-224-ieeejbhi-singlem-single-channel-la/b-controls/r1/`.

| # | Control | Strategy Description | Reward | Pass / Total | Failed Families | Pooled `W` (≤0.731) | Pooled `H` (≤1.425) | Pooled `L` (≤0.117) | Pooled `T` (≤1.920) | Pooled `R0` (≤0.114) | Pooled `R48` (≤0.114) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `01_nop` | Untouched starter workspace | **0.0** | 6 / 7 | 1 (crash) | — | — | — | — | — | — |
| 2 | `02_standalone_bypass` | Exact `receive`, top-164 DCT `pack` bypassing frozen CUDA hooks | **0.0** | 19 / 66 | 8 | 29.3018 | 6.9899 | 28.4175 | 83.0422 | 242.0645 | 233.7216 |
| 3 | `03_decoupled_static_lp95` | Exact `receive` + hooked call, static LP95+Top69 DCT (no fault removal / no feature opt) | **0.0** | 24 / 66 | 7 | 29.2543 | 6.7860 | 28.4349 | 82.9859 | 242.1635 | 233.7601 |
| 4 | `04_r0_archived_winner_exact` | Archived Round-0 winning strategy (`r0/codec`: OBS + 305-step BFGS) | **0.0** | 19 / 66 | 8 (budget + quality) | 29.2913 | 7.0071 | 28.4477 | 83.1775 | 242.2236 | 233.8013 |
| 5 | `05_r0_archived_winner_budget_trimmed` | Archived Round-0 winner trimmed to 180 BFGS steps (within `448B` budget) | **0.0** | 24 / 66 | 7 | 29.2914 | 7.0072 | 28.4477 | 83.1780 | 242.2240 | 233.8017 |
| 6 | `06_strong_competent_offset_lp95_adam` | Strong competent end-to-end baseline: greedy discrete step-run offset detector + LP95+Top69 + 90-step Adam on CUDA | **0.0** | 31 / 66 | 7 | 1.0101 | 1.1979 | 0.7554 | 3.3495 | 15.5488 | 13.4998 |
| 7 | `07_strong_gn_naive_median_fault` | Exact 128-row Jacobian Gauss-Newton + naive median-filter outlier suppression | **0.0** | 24 / 66 | 7 | 28.8956 | 7.3951 | 27.9027 | 81.5418 | 243.7281 | 233.6001 |
| 8 | `08_stopband_lp95_bfgs` | Stop-band matched-filter offset removal + coupled 180-step BFGS WITHOUT OBS support selection | **0.0** | 64 / 66 | 1 (`regime_2_fast` R0/R48) | 0.6061 | 1.1588 | 0.0973 | 1.5617 | 0.1131 | 0.1127 |
| 9 | `09_stopband_r0_obs_no_LT` | Stop-band offset removal + Round-0 OBS + 180-step BFGS WITHOUT `L`/`T` coupling | **0.0** | 59 / 66 | 7 (`L` across all scopes) | 0.4371 | 1.0493 | 0.2742 | 1.4998 | 0.1082 | 0.1082 |
| 10 | `10_stopband_lp95_gn` | Stop-band offset removal + LP95+Top69 + 3-iter exact 128-row Jacobian Gauss-Newton | **0.0** | 65 / 66 | 1 (`regime_2_fast` W) | 0.6992 | 1.2115 | 0.0825 | 1.6939 | 0.0686 | 0.0681 |

Every single wrong control — including the archived Round-0 winning strategy (exact and budget-trimmed), a full end-to-end competent greedy-offset + LP95 + Adam implementation, and three high-caliber stopband-fault-aware ablations omitting OBS support selection or `L`/`T` coupling — scores `0.0`.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

- **`harbor run ... -a oracle`**: `reward = 1.0`, `66/66` cases passed, `0` exceptions, total verifier runtime `94.862 s` (candidate subprocess `91.445 s` vs `480 s` limit; `verifier.timeout_sec = 600.0 s` = `6.32x` verify time), peak RSS `2304.4 MiB <= 3072 MiB`, peak CUDA reserved `840.0 MiB <= 2048 MiB`, views/row `414 <= 448`, receiver probe forward max error `0.000e+00`, VJP max error `1.863e-09`, `B=4` permutation invariance relative diff `0.0` on all 6 metrics.
- **`harbor run ... -a nop`**: `reward = 0.0`, `6/7` cases passed (`1` failed on `candidate_subprocess_completed`), `0` exceptions.

### Oracle Quantitative Performance & Headroom (All 42 Continuous SLAs >= +15.69%)

| Scope | `W` (val / lim / hr) | `H` (val / lim / hr) | `L` (val / lim / hr) | `T` (val / lim / hr) | `R0` (val / lim / hr) | `R48` (val / lim / hr) |
|---|---|---|---|---|---|---|
| **All traces (384)** | 0.4875 / 0.731 (**+33.3%**) | 1.1017 / 1.425 (**+22.7%**) | 0.0958 / 0.117 (**+18.1%**) | 1.4844 / 1.920 (**+22.7%**) | 0.0849 / 0.114 (**+25.6%**) | 0.0847 / 0.114 (**+25.7%**) |
| **Regime 0: Rhythms (64)** | 0.4826 / 0.726 (**+33.5%**) | 1.0994 / 1.430 (**+23.1%**) | 0.0976 / 0.120 (**+18.7%**) | 1.4656 / 1.920 (**+23.7%**) | 0.0872 / 0.115 (**+24.2%**) | 0.0870 / 0.113 (**+23.0%**) |
| **Regime 1: Sleep (64)** | 0.4521 / 0.680 (**+33.5%**) | 1.0810 / 1.400 (**+22.8%**) | 0.0892 / 0.108 (**+17.4%**) | 1.5118 / 1.900 (**+20.4%**) | 0.0795 / 0.109 (**+27.1%**) | 0.0804 / 0.109 (**+26.2%**) |
| **Regime 2: Fast activity (64)** | 0.5469 / 0.790 (**+30.8%**) | 1.1291 / 1.470 (**+23.2%**) | 0.1005 / 0.124 (**+19.0%**) | 1.4940 / 1.970 (**+24.2%**) | 0.0879 / 0.121 (**+27.3%**) | 0.0877 / 0.120 (**+26.9%**) |
| **Regime 3: Evoked & spike-wave (64)** | 0.4392 / 0.700 (**+37.3%**) | 1.0836 / 1.430 (**+24.2%**) | 0.0900 / 0.109 (**+17.5%**) | 1.4561 / 1.920 (**+24.2%**) | 0.0799 / 0.110 (**+27.4%**) | 0.0793 / 0.110 (**+27.9%**) |
| **Regime 4: Switches & blinks (64)** | 0.4810 / 0.777 (**+38.1%**) | 1.1003 / 1.460 (**+24.6%**) | 0.0938 / 0.122 (**+23.1%**) | 1.4804 / 1.980 (**+25.2%**) | 0.0870 / 0.121 (**+28.1%**) | 0.0889 / 0.119 (**+25.3%**) |
| **Regime 5: Muscle & contact (64)** | 0.5153 / 0.815 (**+36.8%**) | 1.1159 / 1.480 (**+24.6%**) | 0.1029 / 0.122 (**+15.7%**) | 1.4978 / 2.020 (**+25.9%**) | 0.0874 / 0.122 (**+28.4%**) | 0.0843 / 0.124 (**+32.0%**) |

Minimum oracle headroom across all 42 continuous SLAs is **+15.69%** (`regime_5_muscle_contact_L`), with binding pooled axes cleanly in the `18%–26%` range (`L: +18.1%`, `H/T: +22.7%`, `R0/R48: +25.6%/+25.7%`). Temporary Docker verify image `bmebench-b-bme-224-ieeejbhi-singlem-single-channel-la:verify` was removed after control runs and zero orphaned containers remain.
