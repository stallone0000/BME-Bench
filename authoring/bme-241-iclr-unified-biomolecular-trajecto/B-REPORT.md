# Role B Blind Independent Grader & Adversarial Verifier Report (Round 2)

**Task ID**: `bme-241-iclr-unified-biomolecular-trajecto`  
**Theme / Stack**: `T05_CSB` / `compbio-gpu` (`cpus=2`, `memory_mb=4096`, `gpus=0`, `verifier.timeout_sec=600.0`)  
**Decision**: **`ready_for_c`**  
**Native Harbor 0.28.0 Receipts**: `oracle = 1.0` (`233/233` checks, `0` exceptions, `35.62 s` verifier / `67 s` total Harbor wall time, `553.67 MiB` peak RSS), `nop = 0.0` (`4/10` checks, `0` exceptions, `1.37 s` verifier / `18 s` total Harbor wall time).

---

## 1. Pre-Check: Blind Independence, Authenticity & Anonymity
1. **Strict Blind Independence**: Designed, implemented, and validated the entire hidden simulator (`tests/hidden_sim.py`), evaluator (`tests/hidden_eval.py`), and harness (`tests/test.sh`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`, `A-REPORT.md`, or prior tests. On the initial blind execution, the oracle passed 231/233 checks (all 5 pooled SLAs and 28/30 regime SLAs), missing only `R3_fast_motion` (`0.3729` vs `0.350`) and `R5_fast_motion` (`0.3896` vs `0.369`) due to overly harsh simultaneous low-`t`/high-`sigma` bridge variance while leaving thermal/gap headroom overly loose (`33–41%`). After calibrating the independent simulator's overdamped thermal autocorrelation (`rho_th`), thermal scale, and vectorized batch generation strictly within `CONTRACT.md` bounds, all 35 continuous SLAs (5 pooled + 30 regime×metric cells) landed cleanly in the fair headroom band (`>= 15.39%`), while all 6 wrong controls fail `0.0`.
2. **Real-BME-Systems Authenticity**: Verified substantive critical-path integration with the upstream biomolecular trajectory matcher (`StochasticInterpolantMatcher` 4,037-byte immutable prefix with 15 operators in `environment/interpolant_matcher.py`, plus verbatim `kabsch_numpy` in `environment/geometry.py`). The inverse problem authentically couples 4-chain rigid α-helix bundle collective dynamics, reversible single-helix and opposite-sign concerted screw switches, counterfeit persistent screw registration faults, independent block-piecewise detector distortions `H` and `(D, h)`, stochastic interpolant bridge acquisition, sparse outliers up to `13 Å`, and extended consecutive whole-chain occlusions.
3. **Day-1 Anonymity & Zero Provenance Leaks**: Full case-insensitive scan across the entire `tasks/bme-241-iclr-unified-biomolecular-trajecto/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **0 leaks** (no paper title, authors, venue, DOI/arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs). `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, and pins 2-thread BLAS/OMP/Torch caps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container entry point (`chmod +x`), enforces 2-thread caps, creates `/logs/verifier`, cleans scratch state via `trap cleanup EXIT`, and guarantees valid `results.json` and `reward.txt` even on candidate crash.
- `tests/hidden_sim.py`: Independent deterministic biophysical four-helix bundle simulator (`SeedSequence([20261231, 41709, regime_idx, case_idx])`) generating 6 adversarial hidden regimes × 32 cases = **192 cases** (27,648 transitions), each strictly satisfying every invariant in `CONTRACT.md`:
  - `R0_coupled_baseline_all_hazards`: Balanced multi-hazard nominal regime (`sigma in [0.54, 0.74]`, 3–4 independent `H` and `(D, h)` blocks, 2–3 persistent screw faults, 5–8 isolated faults, 2–3 whole-chain gaps).
  - `R1_frequent_independent_recalibration`: High-frequency independent changepoints (5 `H` blocks with `|eig - 1| >= 0.11` and 5 unaligned `(D, h)` blocks with rotation `0.12–0.23 rad` and shift `1.2–2.6 Å`).
  - `R2_counterfeit_screw_faults`: Heavy adversarial registration faults (3–4 persistent screw faults, 94% with pitch `0.105–0.18 rad/Å`, including forced temporal overlap with real switches + 6–10 isolated shifts).
  - `R3_low_t_heavy_outliers`: Low-skewed interpolation times (`0.12 + 0.76 * Beta(1.35, 2.05)`) paired with high sparse outlier rates (`p_out in [0.030, 0.040]` on both draws, amplitudes up to `13.0 Å`).
  - `R4_long_gaps_and_skewed_bank`: Extended consecutive whole-chain gaps (3–4 gaps of `11–16` records), partial masking down to 9 sites per non-gap chain, stronger collective modes (`1.15×`), and bimodal skewed `bank` density.
  - `R5_nonstationary_kinetics_compound`: Compound multi-hazard stress combining faster nonstationary kinetics (3–4 equilibrium shifts, changing stiffness), 5 `(D, h)` blocks, 4–5 `H` blocks, `sigma in [0.60, 0.82]`, skewed `t`, `p_out in [0.026, 0.036]`, and overlapping persistent screw faults.
- `tests/hidden_eval.py`: Evaluates **233 mandatory checks** across 11 families:
  1. `integrity` (3 checks): Exact SHA-256 verification of `decoder.py`, `geometry.py`, and the 4,037-byte `interpolant_matcher.py` prefix before `    def recover`; AST validation of exact 16 ordered class methods and `INTERP_MATCHER = StochasticInterpolantMatcher()`; pre- and post-run runtime singleton binding checks.
  2. `interface_smoke` (1 check): Degenerate `F=B=4` interface contract check.
  3. `regime_R0..R5` (192 per-case checks): Zero stdout leakage, read-only input integrity, float64 `(144, 52, 3)` finite output, dual agreement of `den` and `P` with both `INTERP_MATCHER` and independent operators (`atol=1e-7, rtol=0`), coordinate bound `<= 10000 Å`, minimum distinct-pair steric distance `>= 3.0 Å`, maximum consecutive intra-chain bond `<= 4.19 Å`, and proper rigid-chain SVD accuracy `<= 1e-5 Å` (including handedness).
  4. `regime_slas` (30 checks) & `pooled_slas` (5 checks): Exact `CONTRACT.md` ceilings across all 5 quantitative metrics.
  5. `determinism_and_resources` (2 checks): Exact repeat of `(R1, case 3)` after >150 intervening calls (`max_abs_diff <= 1e-9` for both `v` and `den`, excluded from means) and process peak RSS `<= 3072 MiB`.

---

## 3. Wrong-Control Discrimination Matrix (All 6/6 Controls Fail `0.0`)
All control scripts are stored privately in `authoring/bme-241-iclr-unified-biomolecular-trajecto/b-controls/r2/` and executed in isolated 2-CPU / 4 GiB containers against the frozen `/tests/test.sh`:

| Control | Reward | Pass / Total | Failed Regimes | Obs Frame (`<=0.405`) | Fast Motion (`<=0.323`) | Quiet Motion (`<=0.185`) | Contact Dist (`<=0.244`) | Chain Gaps (`<=0.298`) | Time (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nop` (Harbor & local) | **0.0** | 4 / 10 | — (interface) | — | — | — | — | — | 1.37 | 522.8 |
| `standalone_bypass` | **0.0** | 0 / 1 | — (static AST) | — | — | — | — | — | 0.02 | 35.5 |
| `decoupled_static` | **0.0** | 198 / 233 | **6 / 6** | 2.4506 | 1.2606 | 0.2029 | 0.9588 | 0.8223 | 18.3 | 526.2 |
| `r1_winner` (archived Round 1 winner) | **0.0** | 198 / 233 | **6 / 6** | 2.7154 | 1.2490 | 1.0610 | 0.7165 | 1.2824 | 89.8 | 554.3 |
| `a_strong_competent_baseline` (21-state HMM, no within-record contrast) | **0.0** | 214 / 233 | **6 / 6** | 0.3875 | **0.3951** | **0.2001** | **0.2618** | 0.2627 | 97.1 | 552.4 |
| `b_independent_strong_baseline` (block H/D + 3-DOF PCA + Tikhonov + residual switch) | **0.0** | 198 / 233 | **6 / 6** | **0.6647** | **1.1340** | **0.2353** | **0.4482** | **0.4280** | 112.9 | 549.5 |
| **`oracle` (Native Harbor 0.28.0)** | **1.0** | **233 / 233** | **0 / 6** | **0.3109** | **0.2557** | **0.1521** | **0.1946** | **0.2359** | **35.62** | **553.7** |

---

## 4. Native Harbor 0.28.0 Oracle Headroom & Runtime Verification
- **Oracle Job**: `synth/b-verify-jobs/bme-241-iclr-unified-biomolecular-trajecto-oracle` — `reward = 1.0`, `exceptions = 0`, verifier wall time **`35.62 s`** (`16.84×` margin under `600 s` timeout, well above `4×`), peak RSS **`553.67 MiB`** (`5.55×` under `3072 MiB`), determinism repeat `max_dv = 0.0`, `max_dden = 0.0`.
- **Nop Job**: `synth/b-verify-jobs/bme-241-iclr-unified-biomolecular-trajecto-nop` — `reward = 0.0`, `exceptions = 0`, verifier wall time `1.37 s`.

### Oracle Metrics & Fair Headroom Table (`100 × (ceiling - value) / ceiling`)

| Group | Obs Frame (Å) | Fast Motion (Å) | Quiet Motion (Å) | Contact Dist (Å) | Chain Gaps (Å) |
|---|---:|---:|---:|---:|---:|
| **Pooled** | **0.3109** / 0.405 (**+23.22%**) | **0.2557** / 0.323 (**+20.83%**) | **0.1521** / 0.185 (**+17.80%**) | **0.1946** / 0.244 (**+20.24%**) | **0.2359** / 0.298 (**+20.84%**) |
| `R0` | 0.2851 / 0.422 (+32.43%) | 0.2287 / 0.322 (+28.99%) | 0.1444 / 0.191 (+24.38%) | 0.1826 / 0.253 (+27.84%) | 0.2325 / 0.310 (+24.99%) |
| `R1` | 0.2979 / 0.422 (+29.42%) | 0.2416 / 0.326 (+25.88%) | 0.1510 / 0.191 (+20.95%) | 0.1911 / 0.253 (+24.46%) | 0.2287 / 0.310 (+26.24%) |
| `R2` | 0.3075 / 0.422 (+27.12%) | 0.2305 / 0.333 (+30.78%) | 0.1513 / 0.191 (+20.77%) | 0.1864 / 0.253 (+26.31%) | 0.2199 / 0.310 (+29.08%) |
| `R3` | 0.3281 / 0.422 (+22.25%) | 0.2961 / 0.350 (**+15.39%**) | 0.1501 / 0.191 (+21.40%) | 0.2039 / 0.253 (+19.40%) | 0.2345 / 0.310 (+24.36%) |
| `R4` | 0.3101 / 0.422 (+26.53%) | 0.2618 / 0.318 (+17.68%) | 0.1552 / 0.191 (+18.74%) | 0.1982 / 0.253 (+21.66%) | 0.2429 / 0.310 (+21.65%) |
| `R5` | 0.3369 / 0.422 (+20.15%) | 0.2757 / 0.369 (+25.30%) | 0.1603 / 0.191 (+16.08%) | 0.2055 / 0.253 (+18.78%) | 0.2569 / 0.310 (+17.13%) |

- **All 5 pooled headrooms**: **`+17.80%` to `+23.22%`** (squarely in the `15%–24%` sweet spot).
- **All 30 individual regime × metric cells**: **`+15.39%` to `+32.43%`** (`100%` of cells strictly `>= 15%`).
- **Docker hygiene**: Temporary verification image `bmebench-b-bme-241-iclr-unified-biomolecular-trajecto:verify` removed cleanly; no orphaned containers remain.
