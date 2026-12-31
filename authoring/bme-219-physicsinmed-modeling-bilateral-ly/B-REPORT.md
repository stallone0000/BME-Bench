# Role B Blind Independent Verification Report — `bme-219-physicsinmed-modeling-bilateral-ly` (Round 1)

## 1. Blind Pre-Check & Real-BME-Systems Audit
- **Blind Protocol**: Designed, calibrated, and froze the entire hidden verifier (`tests/immutable.sha256`, `tests/phantom_gen.py`, `tests/verify_bme219.py`, `tests/test.sh`) strictly from the agent-visible surface (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Public Surface**: Verified all 9 public SHA-256 digests against `PUBLIC-HANDOFF.md`; zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, hostnames, usernames, or mirror URLs appear anywhere in `instruction.md`, `task.toml`, or `environment/**`. Preserved third-party attribution `tests/NOTICE` outside `/workspace`.
- **Docker & Runtime**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64` with default root user, thread limits (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and offline execution (`allow_internet = false`).
- **Real-BME-Systems Authenticity**: Authentic coupled biomedical physics & radiotherapy inverse-planning system built directly on the upstream binary Bayesian lymphatic drainage graph (`graph.py`, `modalities.py`, `unilateral.py`, `bilateral.py`), integrating:
  1. Exact paired bilateral Bayesian state inference and 256-mask geographic miss tables via immutable `Unilateral.state_dist`, `Bilateral.state_dist`, and `Bilateral.posterior_state_dist`;
  2. Multi-frame dynamic functional projection reconstruction separating latent functional reserve `F` from transient blood-pool `H` under frame-to-frame gain/bias jumps, narrow tracer washout (`[1.9, 2.6]`), detector dropout, Gaussian noise, and 12%–23% heavy-tailed isolated + contiguous streak artifacts;
  3. Setup-robust bilateral elective nodal inverse planning over discrete masks and continuous shaped-field weights subject to hard target coverage/hotspot, organ max, cord max, and non-convex worst-case organ dose-volume cardinality (`<= 4` of 12 subregions exceeding `volume` across all setups), optimizing 5 competing objectives (3 organ functional exposures, integral bath, and quadratic incidental-dose residual disease burden).

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Artifacts**:
  - `tests/immutable.sha256` — exact byte digests for `graph.py`, `modalities.py`, `unilateral.py` (prefix 563 B), and `bilateral.py` (prefix 1027 B).
  - `tests/phantom_gen.py` — deterministic generator for 5 direct `Unilateral.evidence` cases, 11 unscored boundary phantoms (+ repeat of `B00`), and 6 adversarial scored regimes × 40 phantoms = 240 scored phantoms.
  - `tests/verify_bme219.py` — isolated blind grader checking integrity, module origins, unmodified bytecode of immutable methods, live-call anti-bypass interception (`Unilateral.evidence`, `Unilateral.state_dist`, `Bilateral.state_dist`, `Bilateral.posterior_state_dist`), zero stdout, zero input mutation, numerical accuracy (`<= 2e-9` posterior/miss/evidence, `<= 1e-12` evidence-arg matching and stateless repeat consistency), all diagnostic and physical safety constraints, per-regime and pooled SLAs (zero tolerance), peak RSS `<= 3 GiB`, and CPU ratio `<= 2.35`.
  - `tests/test.sh` — crash/timeout-safe Harbor 0.28.0 main-container entrypoint (`timeout 570`, `trap cleanup EXIT`, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- **Hidden Families (`10` families, `295` total checks)**:
  1. `integrity_and_origins` (1 check): full/prefix SHA-256 digests, `/workspace/*.py` realpath origins, unmodified bytecode signatures of immutable methods.
  2. `direct_evidence` (5 checks): direct `Unilateral.evidence` on all-unobserved, all-negative, all-positive, discordant mixed, and extreme probability inputs (`<= 2e-9`).
  3. `boundary_and_statelessness` (12 checks): 11 distinct edge cases (`D=1,B=8,N=36`, `D=64,B=192,N=96`, all unobserved, all negative, all positive `field=255`, discordant asymmetric modalities, extreme low/high probs, exact-index `D=41` strict `< tau` tie check, interpolated `D=40` check, tight `volume=0.05` / cord / weight check) + repeat of `B00` after intervening cases (`<= 1e-12`).
  4. `regime_0_lateralized_high_artifact` (40 cases + 5 SLAs): lateralized drainage, strong alternating gain/bias jumps, 18%–23% heavy-tailed streak & isolated artifacts.
  5. `regime_1_bilateral_narrow_washout` (40 cases + 5 SLAs): bilateral drainage, narrow washout `[1.95, 2.48]`, negative `F`–`H` correlation across all 3 organs, elevated readout noise (`0.007–0.011`).
  6. `regime_2_discordant_scans_high_dropout` (40 cases + 5 SLAs): discordant dual-modality scans with high unobserved rate and 16%–22% contiguous detector bin dropout per frame.
  7. `regime_3_setup_sensitive_cord_tight` (40 cases + 5 SLAs): strong opposing setup shifts, cord-trap beams, tight `volume`.
  8. `regime_4_heavy_field_overlap_crossdose` (40 cases + 5 SLAs): larger `D` (`40–64`), stronger cross-dose coupling & hotspot pressure across neighboring/bilateral levels.
  9. `regime_5_coupled_dvh_multi_stress` (40 cases + 5 SLAs): combined bilateral drainage, narrow washout, tight `volume`, high setup shift, cord proximity, and 18%–23% streak artifacts.
  10. `pooled_and_resources` (7 checks): 5 pooled SLA means across all 6 regimes + peak RSS `<= 3072 MiB` + process CPU ratio `<= 2.35`.

## 3. Discrimination Control Matrix (Private Role B Controls + Archived R0 Winner)
All controls ran in fresh `--rm --cpus=2` containers against `/tests/test.sh` (scripts kept privately in `authoring/bme-219-physicsinmed-modeling-bilateral-ly/b-controls/r1_controls/`):

| Candidate | Reward | Pass / Total | Failed Families | Pooled `ipsi` (≤0.0145) | Pooled `contra` (≤0.0145) | Pooled `swallow` (≤0.0145) | Pooled `bath` (≤1.535) | Pooled `residual` (≤0.526) | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Role B Independent Blind Oracle | **1.0** | 295 / 295 | 0 | 0.011072 | 0.011104 | 0.011104 | 1.175144 | 0.414705 | 27.21s |
| Control 1: `nop` (untouched starter) | **0.0** | 3 / 295 | 9 | N/A | N/A | N/A | N/A | N/A | 9.24s |
| Control 2: `standalone_bypass` (skips `posterior_state_dist` / `evidence`) | **0.0** | 8 / 295 | 8 | N/A | N/A | N/A | N/A | N/A | 8.86s |
| Control 3: `decoupled_no_res` (exact Bayes + GN `F` + DVH-4, ignores residual) | **0.0** | 288 / 295 | 7 | 0.008979 | 0.009007 | 0.009002 | 0.952874 | **1.019287** | 19.40s |
| Control 4a: `strong-competent-no-H-sep` (robust gain/bias + DVH-4 + residual, no `H` sep) | **0.0** | 267 / 295 | 7 | **0.043989** | **0.032664** | **0.048873** | 1.261069 | **0.778091** | 16.19s |
| Control 4b: `strong-competent-alt-huber` (alternating Huber `F,H` + gain/bias + DVH-4 + residual) | **0.0** | 263 / 295 | 7 | **0.030786** | **0.028410** | **0.032811** | **1.581626** | **0.789324** | 20.81s |
| Control 4c: `strong-competent-convex-dvh` (exact GN `F` + residual, enforces `U<=vol` on all 12) | **0.0** | 285 / 295 | 7 | 0.013297 | 0.013320 | 0.013313 | 1.231877 | **0.845622** | 20.14s |
| Archived Round-0 Winner (`a-controls/r0_winner`) | **0.0** | 266 / 295 | 8 | **0.063049** | **0.028745** | **0.063206** | 1.021605 | **0.706224** | 26.56s |

Every wrong control (6 independent controls + archived Round-0 `gpt-6.2-sol medium` winner = 7 failing controls) fails `0.0` decisively across 7–9 families. In particular, all strong competent baselines and the archived Round-0 winner fail multiple competing axes across all 6 scored regimes.

## 4. Native Harbor 0.28.0 Double Baseline Results
Executed via `harbor run -e docker`:
- **Harbor `oracle`** (`bme-219-physicsinmed-modeling-bilateral-ly-oracle`):
  - **Reward**: **`1.0`** (`295/295` pass, `0` fail, `0` Harbor exceptions)
  - **Verifier runtime**: **`30.441s`** (`verifier.timeout_sec = 600.0s` -> **`19.7×`** timeout margin, well above `4×`)
  - **Peak RSS**: **`172.73 MiB`** (`<= 3072 MiB`)
  - **CPU ratio**: **`1.540`** (`<= 2.35`)
- **Harbor `nop`** (`bme-219-physicsinmed-modeling-bilateral-ly-nop`):
  - **Reward**: **`0.0`** (`3/295` pass, `292` fail, `0` Harbor exceptions, verifier runtime `8.392s`)

### Harbor Oracle Quantitative Headroom Table

| Scope | Ipsilateral Salivary | Contralateral Salivary | Swallowing | Bath | Residual |
|---|---:|---:|---:|---:|---:|
| **Pooled Limit** | `0.0145` | `0.0145` | `0.0145` | `1.535` | `0.526` |
| **Harbor Oracle Pooled** | `0.011467` (**20.9%**) | `0.011507` (**20.6%**) | `0.011494` (**20.7%**) | `1.215956` (**20.8%**) | `0.429623` (**18.3%**) |
| **Per-Regime Limit** | `0.0148` | `0.0148` | `0.0148` | `1.565` | `0.548` |
| `lateralized_high_artifact` | `0.011475` (22.5%) | `0.011663` (21.2%) | `0.011605` (21.6%) | `1.225308` (21.7%) | `0.429601` (21.6%) |
| `bilateral_narrow_washout` | `0.011872` (19.8%) | `0.011958` (19.2%) | `0.011938` (19.3%) | `1.259051` (19.5%) | `0.429678` (21.6%) |
| `discordant_scans_high_dropout` | `0.010915` (26.3%) | `0.010913` (26.3%) | `0.010938` (26.1%) | `1.161818` (25.8%) | `0.429529` (21.6%) |
| `setup_sensitive_cord_tight` | `0.011734` (20.7%) | `0.011609` (21.6%) | `0.011806` (20.2%) | `1.232064` (21.3%) | `0.429663` (21.6%) |
| `heavy_field_overlap_crossdose` | `0.011565` (21.9%) | `0.011585` (21.7%) | `0.011507` (22.3%) | `1.220222` (22.0%) | `0.429614` (21.6%) |
| `coupled_dvh_multi_stress` | `0.011240` (24.1%) | `0.011314` (23.6%) | `0.011171` (24.5%) | `1.197272` (23.5%) | `0.429651` (21.6%) |

Every single pooled headroom lies strictly in **`18.3%–20.9%`** (right inside the `15%–24%` sweet spot), and every single one of the 30 regime×metric headrooms is **`>= 19.2%`**.

## 5. Verdict
`ready_for_c` — Independent blind verifier frozen, 7/7 wrong controls (including 3 strong competent baselines and the archived Round-0 winner) fail `0.0`, independent blind oracle scores `1.0`, and native Harbor 0.28.0 double baseline achieves `oracle=1.0` (`30.44s`, `0` exceptions) and `nop=0.0` (`0` exceptions).
