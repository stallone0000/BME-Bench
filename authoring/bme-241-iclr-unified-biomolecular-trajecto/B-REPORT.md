# Role B Blind Independent Grader & Verification Report (`bme-241-iclr-unified-biomolecular-trajecto`, Round 1)

## 1. Blind Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Scanned `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`. Zero matches for paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. All public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
- **Container & Runtime Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, and matches `task.toml` (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
- **Real-BME-Systems Authenticity**: Verified genuine computational structural biology inverse problem anchored directly on the upstream `StochasticInterpolantMatcher` (`interpolant_matcher.py`) and `kabsch_numpy` (`geometry.py`) operators. No contract ambiguities, contradictions, or undocumented tie-breaks were found in `CONTRACT.md`.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
Implemented completely independently from `CONTRACT.md` (before inspecting `solution/`):
- Entry point: `tests/test.sh` (Harbor 0.28.0 main-container verifier; `mkdir -p /logs/verifier`, `trap cleanup EXIT`, crash-safe fallback writing `results.json` and `reward.txt`, no network dependency).
- Verifier engine: `tests/verify_hidden.py` (`MASTER_SEED = 2026123099`, 6 hidden regimes × 64 independent cases = 384 scored transitions of length `F = 144`, `N = 52`, `B = 256`, plus 1 determinism repeat after 383 intervening calls = 385 calls; **391 total tracked checks** including 6 static/runtime integrity checks + 384 scored cases + 1 determinism repeat).
- **Anti-Bypass & Invariant Enforcement**:
  - Exact SHA-256 immutability of `/workspace/decoder.py`, `/workspace/geometry.py`, and the 4,037-byte prefix of `/workspace/interpolant_matcher.py` before `    def recover`.
  - AST verification that `StochasticInterpolantMatcher` defines only the exact 16 expected methods and runtime binding checks (pre- and post-execution) confirming `INTERP_MATCHER` is an unpatched instance of `StochasticInterpolantMatcher`.
  - Independent reference re-evaluation of `expectation_on_den` and `drift` (`atol = 1e-7, rtol = 0.0`) on every case, stdout isolation check, read-only input byte-equality check, peak RSS check (`<= 3072 MiB`), steric clearance (`>= 3.0 Å`), consecutive Cα bond length (`<= 4.19 Å`), coordinate magnitude (`<= 10000 Å`), and per-chain proper rigid SVD residual (`<= 1e-5 Å`).
  - Determinism repeat of `R0_coupled_nominal/case_00` after all intervening calls (`max |dv|, |dden| <= 1e-9`).

### Six Independent Hidden Adversarial Regimes (64 Cases Each)
1. `R0_coupled_nominal`: Balanced multi-physics stress with 3 gain blocks (`[0.83, 1.17]`), 2–3 reversible screw excursions (`2.15–3.40 Å`, `0.11–0.175 rad/Å`), 2–3 persistent axial registration faults without spin (with forced overlap), single-record chain faults, sparse outliers (`4.5–12.5 Å`), and 3 whole-chain gaps (`7–11` records).
2. `R1_gain_jumps_anisotropic`: 5 short detector gain blocks with strong anisotropy near contract bounds (`[0.82, 0.89] ∪ [1.11, 1.18]`, min jump `>= 0.14`) despite changing rigid poses.
3. `R2_screw_vs_axial_fault`: High density of 3–4 real screw excursions overlapping 3–4 spinless persistent axial registration faults and elevated single-record chain faults (`p_reg1 = 0.14`).
4. `R3_low_t_heavy_outliers`: Elevated bridge noise (`sigma in [0.78, 0.98]`), low-`t`-skewed interpolation times (`65%` in `[0.11, 0.34]`), and severe sparse outliers (`p = 0.042` on both draws, up to `12.9 Å`) plus frequent single-record chain faults (`p_reg1 = 0.15`).
5. `R4_long_chain_gaps_collective`: 4 extended whole-chain missing gaps (`10–16` records each) during strong collective mode transitions with skewed static `bank` density (`70/20/10` mixture weights).
6. `R5_nonstationary_kinetics`: Alternating stiff quiet plateaus and fast underdamped equilibrium shifts, 4 gain blocks, wide `t in [0.12, 0.88]`, skewed `bank`, and overlapping screw excursions vs axial faults.

## 3. Discrimination Control Matrix (All Evaluated on Frozen Verifier)
All 8 wrong controls — including 4 independent Role B controls, the archived Round 0 winning strategy (`r0_winner`), and 3 Role A strong-baseline/ablation controls — scored **`0.0`**!

| Control | Reward | Wall (s) | Peak RSS (MiB) | Case Checks | Failed Regimes | Pooled Obs Frame (`<=0.446`) | Pooled Fast (`<=0.355`) | Pooled Quiet (`<=0.190`) | Pooled Contacts (`<=0.00591`) | Pooled Gaps (`<=0.324`) | Failure Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `harbor_nop` (Control 1) | **0.0** | 0.7 | 942.0 | 6/391 | 6/6 | — | — | — | — | — | Raises `NotImplementedError` |
| `standalone_bypass` (Control 2) | **0.0** | 9.9 | 947.3 | 6/391 | 6/6 | — | — | — | — | — | Caught by independent `drift` check & post-binding check |
| `decoupled_uncalibrated` (Control 3) | **0.0** | 33.9 | 947.5 | 14/391 | 6/6 | 2.787* | 1.671* | 1.805* | 0.02956* | 4.659* | Fails steric geometry (`<3.0 Å`) & all 6 regimes |
| `b_strong_baseline` (Control 4, Role B) | **0.0** | 124.7 | 950.4 | 360/391 | 6/6 | 0.780* | 0.543* | 0.370* | 0.01402* | 0.749* | Global gain + fixed Tikhonov; fails clashes + all 6 regimes |
| `a_strong_baseline` (Control 5, Role A) | **0.0** | 35.6 | 973.1 | 391/391 | 6/6 | **0.4470** | **0.3571** | **0.2156** | **0.006245** | 0.2821 | Valid geometry; fails 6/6 regimes & 4/5 pooled axes |
| `a_uncalibrated` (Control 6, Ablation) | **0.0** | 45.4 | 971.4 | 391/391 | 6/6 | **0.7988** | 0.3231 | **0.2109** | **0.007504** | **0.3364** | Valid geometry; fails 6/6 regimes & 4/5 pooled axes |
| `a_matched_filter` (Control 7, Ablation) | **0.0** | 45.8 | 973.1 | 391/391 | 5/6 | 0.3967 | 0.3365 | **0.2060** | **0.006062** | 0.2658 | Valid geometry; fails 5/6 regimes & 2/5 pooled axes |
| `r0_winner` (Control 8, Archived R0) | **0.0** | 217.0 | 1021.6 | 391/391 | 6/6 | **1.0065** | **0.6523** | **0.4373** | **0.012403** | **0.4687** | Valid geometry; fails 6/6 regimes & 5/5 pooled axes |
| **`harbor_oracle`** | **1.0** | **50.0** | **970.9** | **391/391** | **0/6** | **0.3174** | **0.2397** | **0.1519** | **0.004815** | **0.2264** | **Passes 100% of integrity, geometry, determinism & SLA checks** |

*\*For controls with per-case steric failures, shown metrics are `R0_coupled_nominal` means over geometry-valid cases.*

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
- **Harbor `oracle` job**: `bme-241-iclr-unified-biomolecular-trajecto-oracle` — Reward **`1.0`**, `0` exceptions, total Harbor job time `63s`, verifier runtime **`49.985s`** (**12.0×** headroom vs `600s` timeout), peak RSS **`970.89 MiB`** (`<= 3072 MiB`), determinism `max_abs_diff_v = 0.0`, `max_abs_diff_den = 0.0`.
- **Harbor `nop` job**: `bme-241-iclr-unified-biomolecular-trajecto-nop` — Reward **`0.0`**, `0` exceptions, total Harbor job time `14s`, verifier runtime `0.7s`.

| Metric | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Regime Oracle | Regime Ceiling | Worst-Regime Headroom | Worst Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| Observation frame (Å) | 0.317425 | 0.44600 | **28.83%** | 0.334817 | 0.47000 | **28.76%** | `R3_low_t_heavy_outliers` |
| Fast motion (Å) | 0.239674 | 0.35500 | **32.49%** | 0.266891 | 0.36900 | **27.67%** | `R5_nonstationary_kinetics` |
| Quiet motion (Å) | 0.151911 | 0.19000 | **20.05%** | 0.157021 | 0.19500 | **19.48%** | `R4_long_chain_gaps_collective` |
| Contact disagreement | 0.004815 | 0.00591 | **18.53%** | 0.005354 | 0.00613 | **12.66%** | `R5_nonstationary_kinetics` |
| Chain gaps (Å) | 0.226352 | 0.32400 | **30.14%** | 0.231513 | 0.32900 | **29.63%** | `R2_screw_vs_axial_fault` |

### Per-Regime Oracle Headroom (%)
| Regime | Obs Frame | Fast Motion | Quiet Motion | Contacts | Chain Gaps | Pass |
|---|---:|---:|---:|---:|---:|:---:|
| `R0_coupled_nominal` | 34.0% | 35.9% | 24.0% | 22.3% | 35.4% | PASS |
| `R1_gain_jumps_anisotropic` | 36.0% | 38.0% | 23.2% | 24.3% | 32.0% | PASS |
| `R2_screw_vs_axial_fault` | 29.4% | 34.9% | 20.8% | 22.4% | 29.6% | PASS |
| `R3_low_t_heavy_outliers` | 28.8% | 32.0% | 21.4% | 21.6% | 30.6% | PASS |
| `R4_long_chain_gaps_collective` | 33.3% | 41.8% | 19.5% | 25.4% | 29.9% | PASS |
| `R5_nonstationary_kinetics` | 33.3% | 27.7% | 23.8% | 12.7% | 29.7% | PASS |

## 5. Verdict
All blind authenticity, anonymity, anti-bypass, discrimination (8/8 wrong controls including strong competent baselines, single-mechanism ablations, and archived `r0_winner` score `0.0`), and native Harbor 0.28.0 double-baseline (`oracle = 1.0`, `nop = 0.0`) criteria pass cleanly. Status: **`ready_for_c`**.
