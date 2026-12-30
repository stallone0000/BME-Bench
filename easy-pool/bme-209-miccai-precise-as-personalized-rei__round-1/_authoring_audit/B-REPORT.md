# BME-Bench Role B Blind Independent Verifier Report — `bme-209-miccai-precise-as-personalized-rei` (Round 1)

## 1. Strict Blind Pre-Check & Authenticity Audit
- **Blind Protocol**: The entire hidden verifier suite (`tests/hidden_profiles.py`, `tests/ref_engine.py`, `tests/candidate_worker.py`, `tests/run_verifier.py`, `tests/test.sh`) was designed, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`, `A-REPORT.md`, or `a-controls/`.
- **Manifest Integrity**: All 11 agent-visible file SHA-256 digests matched `PUBLIC-HANDOFF.md` byte for byte.
- **Day-1 Anonymity & Container Hygiene**: Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, `frozen.npy`, or `tests/**`. `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64` with default root user and CPU thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Verified genuine integration with the frozen 6-layer, 8-head Transformer echocardiography `StudyReader` (`afa/reader.py`, `afa/frozen.npy`, 302,291 weights) and active feature acquisition environment (`afa/environment.py`), coupled with continuous latent motion susceptibility $z \in [0, 1]$, Bernstein contact-slip probabilities, probe/site cooling-burst thermal dynamics, serial report-processor queueing with partial observability and post-drain disposition splits, semi-infinite worst-case-$z$ posterior release safety bounds, and multi-objective minimax optimization across three unobserved populations.
- **Contract Clarity**: `environment/CONTRACT.md` is mathematically unambiguous and self-contained with zero contradictions or undocumented tie-breaks.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-209-miccai-precise-as-personalized-rei/tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), isolated temporary workspace with `trap cleanup EXIT`, CPU thread caps (`2`), guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` emission even on candidate crash/timeout.
- `tests/candidate_worker.py`: Isolated subprocess running the exact contract call sequence on 12 independent hidden profiles (`reader.predict` -> `Exam` -> `joint` -> `policy`), verifying:
  - `issubclass(Reader, StudyReader)` and evaluation mode (`not reader.training`),
  - `attention_mask(mask_idx)` contract on `None` and 5 CPU Boolean `(B, 4)` test batches (all 16 mask patterns),
  - Forward-hook study counts (`>= 625` studies per prediction on `to_patch_embedding`, `transformer`, `transformer.layers[0][0].fn`, and `mlp_head`),
  - Separate-instance readout with perturbed `mlp_head[1].bias` (`+[0.73, -0.41, 0.29]`),
  - Strict byte-level input immutability and parameter immutability,
  - Two deterministic profile replays (P03 and P06, `<= 1e-12` absolute difference on `logits`, `joint`, and `policy`),
  - Wall-clock budget (`<= 540 s`) and peak RSS (`VmHWM <= 3072 MiB`).
- `tests/ref_engine.py`: Independent exact reference physics & grading engine:
  - Independent float32 `ReferenceReader` over all 625 studies (`<= 5e-5` tolerance),
  - Exact 8-point Gauss-Legendre integration on $[0, 1]$ for `joint` (exact for degree $\le 15$; trajectory degree $\le 9$; tolerance `1e-13 + 1e-7 * |ref|`),
  - Exact degree-9 Chebyshev-Lobatto polynomial recovery (`T_k(2z - 1)`) and exact Chebyshev derivative root-finding (`chebroots`) for semi-infinite worst-case-$z$ release safety on $[0, 1]$ (`<= 0.16 + 1e-10` for $D \in \{0, 1\}$, `<= 0.20 + 1e-10` for $D = 2$),
  - Exact `0.0` forbidden-action verification on all 18,321 rows (root, used slots, time deadline, thermal limit, unusable clip, worst-case-$z$ unsafe),
  - Causal measurability check (`max - min <= 1e-12` across identical visible histories), strict positivity of $P_g(A)$ and $P_g(A, Y=2)$, and unrounded 4-column ratio checks.

## 3. Six Two-Profile Adversarial Clinical/Physical Regimes (`tests/hidden_profiles.py`, 88 Total Checks)
All 12 profiles pass numerical margin clearances (`min_logit_gap >= 0.004`, `min_t_gap >= 0.05`, `min_h_gap >= 0.0004`, `min_f_gap >= 0.10`) and use clinically realistic strictly sub-unit probability budgets calibrated via our independent exact sequence-form minimax LP solver to target `~0.80–0.81` (`19%–21%` headroom).

| Family | Profiles | Adversarial Physical / Clinical Stressor | Checks |
|---|---|---|---|
| `integrity_and_interface` | Global | Immutable SHA-256 pre/post, worker execution, wall/RSS, subclass, eval mode, `attention_mask`, input/param immutability, forward hooks `>=625`, perturbed head bias, 2 replays `<=1e-12` | 12 |
| `regime_0_thermal_slip` | P00, P01 | High burst energy (`0.60–0.82`), asymmetric `tau`, 40 & 46 thermal-only forbidden transitions (`H'+max(L1',L2')>1` within `limit`), plane-order coupling | 12 |
| `regime_1_serial_lag` | P02, P03 | High serial processor lag (`11.2–14.2s`), pipelined scan/drain overlap, post-drain split, **4,408 zero-lag serially-queued pending rows** (`lag=[14.2, 0.0, 14.2, 0.0]`) | 12 |
| `regime_2_pop_minimax` | P04, P05 | Asymmetric 2-vs-1 polarized window impairment across unobserved `g=0,1,2`, steep repositioning/overtime penalty forcing randomized opening & fractional terminal splits | 12 |
| `regime_3_motion_interior` | P06, P07 | Extreme opposing `tilt` (`±0.86`), interior-peaked quadratic Bernstein `strain` (`[0.02, 0.96, 0.02]`), **338 & 354 interior-$z$ posterior safety traps** where endpoints $z \in \{0,1\}$ appear safe | 12 |
| `regime_4_overtime_cliff` | P08, P09 | Rapid clear-window drift (`stay_clear=0.52`), high plane-switch repositioning (`+6.0s`), steep `1.5x` overtime cliff (`regular=11.5–12.0s`) and hard deadline pruning | 12 |
| `regime_5_transformer_fusion` | P10, P11 | Crafted asymmetric `bank` variants leveraging frozen `StudyReader` nonlinear cross-view attention where single-view grades undercall `y=2` and complementary planes disambiguate | 12 |
| `aggregate_service_limits` | All 12 | Unrounded 12-profile mean `<= 1.000` across Col 0 (MAE), Col 1 (Significant Miss), Col 2 (Referral), Col 3 (Overtime Turnaround) | 4 |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed cleanly via native Harbor 0.28.0 (`harbor run -e docker`) with **0 exceptions**:

| Run | Reward | Checks Passed | Worker Wall / Limit | Total Verify / Timeout | Peak RSS / Limit |
|---|---|---|---|---|---|
| Harbor `oracle` | **1.0** | **88 / 88** | `3.70 s` / `540 s` | `9.03 s` / `600 s` (**66.4x** margin) | `749.0 MiB` / `3072 MiB` |
| Harbor `nop` | **0.0** | `3 / 4` (clean `NotImplementedError`) | `0.1 s` / `540 s` | `~15 s` total Harbor | — |

### Oracle Continuous SLA Headroom Table (First-Try Blind Run)

| Axis | Oracle Value | Contract Limit | Headroom |
|---|---|---|---|
| Mean Col 0 (`E[\|D-Y\| \| A]`) | `0.8002` | `<= 1.000` | **19.98%** |
| Mean Col 1 (`P(D<2 \| A, Y=2)`) | `0.7511` | `<= 1.000` | **24.89%** |
| Mean Col 2 (`P(referral)`) | `0.8091` | `<= 1.000` | **19.09%** |
| Mean Col 3 (`E[T + 1.5 max(0, T-regular)]`) | `0.8044` | `<= 1.000` | **19.56%** |
| Worst Regime 0 (`thermal_slip`) | `0.8099` | `<= 1.018` | **20.44%** |
| Worst Regime 1 (`serial_lag`) | `0.8090` | `<= 1.018` | **20.53%** |
| Worst Regime 2 (`pop_minimax`) | `0.8099` | `<= 1.018` | **20.44%** |
| Worst Regime 3 (`motion_interior`) | `0.8094` | `<= 1.018` | **20.49%** |
| Worst Regime 4 (`overtime_cliff`) | `0.8096` | `<= 1.018` | **20.47%** |
| Worst Regime 5 (`transformer_fusion`) | `0.8088` | `<= 1.018` | **20.55%** |

## 5. Independent Wrong-Control Discrimination Matrix (7 / 7 Failed `0.0`)
All controls stored privately in `authoring/bme-209-miccai-precise-as-personalized-rei/b-controls/` and executed against the frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Failed Families | Key Failure Modes / Column Means |
|---|---|---|---|---|---|
| `c1_nop` | Untouched starter workspace | **0.0** | `3 / 4` | 1 | Clean `NotImplementedError` on `exam.joint()` |
| `c2_standalone_bypass` | Compilable bypass returning prototype-mean logits without running `StudyReader` forward path | **0.0** | `74 / 88` | 7 | Forward-hook count `0 < 625`, perturbed head bias fail, all 12 logit checks fail |
| `c3_decoupled_static` | Exact `Reader` + `joint`, fixed slot order & avg-$z$ safety ignoring thermal/lag/minimax | **0.0** | `60 / 88` | 7 | Avg-$z$ illegal releases + Col 0=`2.642`, Col 1=`6.279`, 6/6 regimes fail |
| `c4_strong_tuned_det_dp` | **Strong Competent Baseline #1**: exact `Reader`, exact `joint`, exact degree-9 Chebyshev $z$-safety, exact causal tree + 35-iter MW-tuned deterministic Bellman DP | **0.0** | `76 / 88` | 7 | Fails **6/6 regimes** (`>1.018`) and Col 0 mean (`1.161 > 1.000`) |
| `c5_strong_uniform_avg_lp` | **Strong Competent Baseline #2**: exact `Reader`, exact `joint`, exact worst-case-$z$ safety, exact causal randomized LP optimizing uniform avg over `g` | **0.0** | `75 / 88` | 6 | Fails **5/6 regimes** (`>1.018`) and **2/4 columns** (Col 0=`1.314`, Col 1=`1.233`) |
| `c6_strong_endpoint_z_lp` | **Strong Competent Baseline #3**: exact causal minimax LP checking worst-case-$z$ safety only at endpoints $z \in \{0, 1\}$ | **0.0** | `86 / 88` | 1 | Exact forbidden interior-$z$ releases caught on `p06_policy_valid` and `p07_policy_valid` |
| `c7_r0_strategy_replay` | **Round 0 Winning Strategy Replay**: Markovian joint + full-observability MDP minimax LP ignoring $z$-correlation, pending-lag causality, and worst-case-$z$ safety | **0.0** | `64 / 88` | 6 | Fails all 12 `joint` audits and all 12 `policy_valid` causality/safety checks |

## 6. Conclusion
The blind independent verifier passes all authenticity, anonymity, anti-bypass, discrimination (`7/7` wrong controls fail `0.0`, including 3 strong competent baselines and the Round 0 winning strategy), resource/timeout (`66.4x` margin), headroom (`19.1%–24.9%`), and native Harbor 0.28.0 double-baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions) requirements. Ready for Role C audit (`ready_for_c`).
