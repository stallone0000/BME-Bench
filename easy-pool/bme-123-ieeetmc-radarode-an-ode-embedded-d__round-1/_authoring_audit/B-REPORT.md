# Role B Blind Independent Verification Report — `bme-123-ieeetmc-radarode-an-ode-embedded-d`

## 1. Strict Blind Independence & Pre-Check Audit
- **Blind Protocol**: The entire hidden verifier (`tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d/tests/`) was independently designed, implemented, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/` or any private authoring reports.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified across `instruction.md`, `task.toml`, `environment/**`, and the newly authored `tests/**`. Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs exist in any task-visible or verifier file. All 12 public file SHA-256 hashes match `PUBLIC-HANDOFF.md` verbatim.
- **Docker Base Image & User**: `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image and keeps default root user as required by Harbor Codex.
- **Real-BME-Systems Authenticity**: Confirmed authentic streaming biomedical inverse-problem system integrating the upstream PyTorch ODE cardiac waveform solver (`nets/ODE_solver.py`, `nets/equations.py`, `nets/ode_params.py`, `nets/readout.py`) and module interfaces (`CNNLSTMDecoder`, `ECGParameterEstimator`) with physical 50-receiver switched-bank calibration, correlated motion & burst interference, delayed mechanical reflections, cross-epoch mechanical memory `(L, U)`, and causal epoch-by-epoch streaming inference.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Files created under `tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d/tests/`:
- `test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint enforcing single-thread math (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`), `trap cleanup EXIT`, 590 s outer safety guard, and guaranteed emission of `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `phantom_suite.py`: Independent deterministic 160-session streaming phantom generator (`master_seed=202612309`) implementing the exact physical and balanced factorial specification from `CONTRACT.md`:
  - 4 disjoint 40-session families (`Recovery`, `Alternans`, `Reflection`, `Reposition`), each stratified as 8 Fast sparse, 8 Fast dense, 12 Long sparse, 12 Long dense (`80` Sparse, `80` Dense, `64` Fast, `96` Long, `160` Pooled).
  - Exact kernel construction (`||K[b,0]||_F in [71, 76]`, zero endpoints, 0.55 common mode, opposite-sign `[0.33, 0.52]` coupled + `46%` orthogonal `K[b,1]`), switched-bank receiver response `H[b,m,i,t]`, pilot pulses at 1280/1480 with Sparse (0–3) / Dense (6–9) receiver pilot interference, shared per-epoch white receiver noise (`Uniform[0.38, 2.59]` µm), 4-mode Gaussian-smoothed (`sigma=1.5`, radius 6, half-sample reflect) spatially correlated motion with time-varying `[0.55, 5.2]` µm envelopes, residual sinusoid (`0.005–0.014` rad/sample), Sparse (1–4) / Dense (8–11) 4-channel 41-sample driven bursts, delayed reflections (`43–68` samples, `80–90%` rate in `Reflection`), irregular bounded orientation increments (`[-0.29, 0.29]`) with `±1` boundary reversals and `G/F` endpoint stress in `Reposition`, and persistent mechanical memory `(L, U)` across all 48 beats.
- `verify_main.py`: Independent grading engine executing **246 total mandatory checks**:
  1. `source_integrity` (6 checks): Regular files `<= 1 MiB`, no symlinks, exact SHA-256 on unchanged `nets/{__init__.py,equations.py,ode_params.py,readout.py}`, exact preserved prefix bytes up to `# EDIT BELOW\n` on `decoder.py` and `ODE_solver.py`.
  2. Isolated staging: Stages ONLY the 4 authoritative verifier copies + candidate `decoder.py` & `ODE_solver.py` in a fresh temp directory; ignores any extra files or precomputed outputs in `/workspace`.
  3. `determinism_isolation` (2 checks): Replays 2 representative sessions twice in separate fresh forked single-thread CPU child processes verifying bit-consistent deterministic output (`max_diff <= 1e-9`).
  4. `session_execution` (160 checks): Executes each session in its own fresh forked CPU child process with epoch-by-epoch causal IPC pipes (epoch `e+1` is never transmitted until epoch `e` output is validated and copied), clean empty working directory, `sys.path` stripped of `/workspace` and `/tests`, peak RSS strictly `< 3 GiB`, `580 s` watchdog, coordinate bounds (`0 <= r < N`, `-1 <= s, d <= 1`), adjacent R separation `>= 450 ms` (`>= 90.0` samples across all 47 pairs including epoch boundaries), and authoritative ODE readout rendering (`tests/nets/readout.py`).
  5. `regime:*` (78 checks): All 13 overlapping regimes (`Recovery`, `Alternans`, `Reflection`, `Reposition`, `Sparse`, `Dense`, `Fast`, `Long`, `Fast sparse`, `Fast dense`, `Long sparse`, `Long dense`, `Pooled`) × 6 error axes (`R`, `RR`, `T`, `Wave`, `Cycle`, `Peak`) evaluated against the exact inclusive upper limits from `CONTRACT.md` (zero partial means allowed).

## 3. Discrimination Controls Matrix (5 Independent Wrong Controls)
All controls were stored privately under `authoring/bme-123-ieeetmc-radarode-an-ode-embedded-d/b-controls/v2/` and evaluated in isolated `--cpus=2 --memory=4096m` containers against `/tests/test.sh`:

| Control | Description | Reward | Checks Passed | Sessions OK | Limits Passed (of 78) | Runtime (s) | Key Failure Modes |
|---|---|---:|---:|---:|---:|---:|---|
| 1. `nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 6 / 246 | 0 / 160 | 0 / 78 | 12.4 | Fails determinism + all 160 sessions + all 78 limits |
| 2. `standalone-bypass` | Compilable bypass ignoring physics + extra `/workspace` artifact | **0.0** | 168 / 246 | 160 / 160 | 0 / 78 | 27.8 | Extra file ignored; fails all 78 limits (min headroom `-11176.7%`) |
| 3. `decoupled-static` | Uncalibrated matched filter (`K`), no motion whitening, static `L=U=0`, no reflection | **0.0** | 151 / 246 | 143 / 160 | 0 / 78 | 82.7 | 17 sessions violate `>= 450 ms` separation; fails all 78 limits |
| 4. `strong-competent-baseline` | Full bug-free classical pipeline: high-pass + spatial covariance whitening from `quiet`, switched-bank Huber-IRLS `(G, F)` calibration, DP beat detection, per-beat whitened 2-vibration + reflection search with sub-sample refinement, persistent `(L, U)` memory; lacks spatiotemporal motion GLS, radar burst rejection, & coupled epoch `p`-trajectory | **0.0** | 160 / 246 | 152 / 160 | 0 / 78 | 176.8 | 8 sessions violate `>= 450 ms` separation; even on 152 clean sessions, median errors exceed limits by `1.8×–2.0×` across all 6 axes (`R=3.13`, `RR=4.89`, `T=3.90`, `Wave=0.0503`, `Cycle=0.00984`, `Peak=0.0849`) |
| 5. `r0-winner` | Archived Round-0 `gpt-6.2-sol medium` winning solution (`b-controls/winner/nets`) | **0.0** | 169 / 246 | 160 / 160 | 1 / 78 | 159.8 | Passes only `Recovery/RR` (`2.430 <= 2.687`); fails **77 / 78** limits (Pooled `R=6.615`, `RR=6.190`, `T=6.753`, `Wave=0.08199`, `Cycle=0.014617`, `Peak=0.11341`; min headroom `-425.9%`) |

All **5 / 5** wrong controls score `0.0`.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, `0` Harbor exceptions, `246 / 246` checks passed (`78 / 78` limits, `160 / 160` sessions), `oracle_verify_sec = 133.462 s`, `max_rss_kib = 423,468 KiB` (`413.5 MiB` << `3 GiB`).
  - Timeout ratio: `verifier.timeout_sec / oracle_verify_sec = 600.0 / 133.462 = 4.50× >= 4×`.
- **`nop`**: `reward = 0.0`, `0` Harbor exceptions, `6 / 246` checks passed (`0 / 78` limits, `0 / 160` sessions), `verify_sec = 12.596 s`.

### Oracle Regime Means & Headroom Table (All 78 Limits)
Every single one of the 78 continuous limits falls cleanly in the `16.6%–24.4%` fair headroom band (`min_headroom_pct = +16.61%`, `max_headroom_pct = +24.36%`):

| Regime | R (ms) | RR (ms) | T (ms) | Wave (mV) | Cycle (mV) | Peak (frac) |
|---|---:|---:|---:|---:|---:|---:|
| Recovery | 1.423 (+20.8%) | 2.109 (+21.5%) | 1.664 (+21.2%) | 0.01887 (+24.4%) | 0.004220 (+20.4%) | 0.03820 (+21.7%) |
| Alternans | 1.445 (+20.5%) | 2.150 (+21.0%) | 1.690 (+19.7%) | 0.02096 (+23.4%) | 0.004269 (+20.2%) | 0.03941 (+20.0%) |
| Reflection | 1.445 (+20.8%) | 2.163 (+21.0%) | 1.690 (+21.3%) | 0.01997 (+20.6%) | 0.004216 (+21.9%) | 0.03837 (+22.8%) |
| Reposition | 1.342 (+22.2%) | 2.000 (+23.2%) | 1.638 (+18.9%) | 0.01870 (+21.3%) | 0.004014 (+21.0%) | 0.03744 (+19.7%) |
| Sparse | 1.396 (+22.0%) | 2.081 (+22.6%) | 1.622 (+22.5%) | 0.01947 (+22.9%) | 0.004117 (+21.7%) | 0.03766 (+22.2%) |
| Dense | 1.431 (+20.2%) | 2.130 (+20.7%) | 1.719 (+18.0%) | 0.01978 (+21.9%) | 0.004242 (+20.1%) | 0.03906 (+20.0%) |
| Fast | 1.407 (+21.5%) | 2.119 (+21.2%) | 1.598 (+21.2%) | 0.02398 (+22.4%) | 0.004173 (+21.2%) | 0.03825 (+21.4%) |
| Long | 1.418 (+20.8%) | 2.097 (+22.0%) | 1.719 (+19.7%) | 0.01672 (+22.4%) | 0.004184 (+20.7%) | 0.03842 (+20.8%) |
| Fast sparse | 1.410 (+21.4%) | 2.106 (+21.6%) | 1.572 (+22.3%) | 0.02404 (+22.3%) | 0.004175 (+21.0%) | 0.03793 (+21.7%) |
| Fast dense | 1.404 (+21.5%) | 2.131 (+20.8%) | 1.624 (+20.2%) | 0.02392 (+22.4%) | 0.004172 (+21.5%) | 0.03858 (+21.1%) |
| Long sparse | 1.387 (+22.4%) | 2.064 (+23.2%) | 1.656 (+22.7%) | 0.01643 (+23.6%) | 0.004078 (+22.3%) | 0.03747 (+22.5%) |
| Long dense | 1.449 (+19.2%) | 2.130 (+20.7%) | 1.782 (+16.6%) | 0.01701 (+21.4%) | 0.004290 (+19.1%) | 0.03937 (+19.2%) |
| **Pooled** | **1.414 (+21.1%)** | **2.106 (+21.7%)** | **1.671 (+20.3%)** | **0.01962 (+22.4%)** | **0.004180 (+20.9%)** | **0.03836 (+21.1%)** |

## 5. Docker Hygiene & Conclusion
- Verification image `bmebench-b-bme-123-ieeetmc-radarode-an-ode-embedded-d:verify` was removed cleanly after control evaluation; all `docker run` invocations used `--rm`.
- **Verdict**: `ready_for_c`.
