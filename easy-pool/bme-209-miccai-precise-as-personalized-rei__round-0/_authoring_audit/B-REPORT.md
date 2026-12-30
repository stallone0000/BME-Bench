# Role B Independent Verifier & Discrimination Report

- **Task ID**: `bme-209-miccai-precise-as-personalized-rei`
- **Theme / Stack**: `T10_TDST` / `physics-robotics`
- **Status**: `ready_for_c`

## 1. Pre-Check & Authenticity Verification

1. **Strict Blind Independence**: All hidden profiles, mathematical reference implementations, adversarial checks, and verifier scripts (`tests/profiles.py`, `tests/worker.py`, `tests/verify.py`, `tests/test.sh`) were designed and frozen solely from the agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) prior to executing native Harbor `oracle` evaluation.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Byte-level scans of `instruction.md`, `task.toml`, `environment/**` (including `afa/frozen.npy`), and `tests/**` confirmed zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
3. **Container Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, keeps the default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
4. **Real-BME-Systems Authenticity**: The task integrates a genuine frozen upstream PyTorch 6-layer, 8-head Transformer `StudyReader` (`afa/reader.py`, 302,291 parameters in `afa/frozen.npy`) for 4-view sequential ultrasound stenosis grading with exact non-stationary Bayesian filtering across 18,321 ordered acquisition histories, strict per-population clinical safety constraints, and multi-population minimax optimal active feature acquisition and stopping.
5. **Contract Audit**: `CONTRACT.md` is unambiguous and self-consistent. All hidden profiles enforce clean margins away from logit argmax ties (`min_logit_margin >= 0.0178` vs `5e-5` readout tolerance), safety thresholds (`min_safety_margin >= 1.2e-6` away from `0.16` and `0.20`), and deadlines (`min_deadline_margin >= 0.013 s` away from `limit`).

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- `tests/test.sh`: Entrypoint with `mkdir -p /logs/verifier`, `trap cleanup EXIT`, thread limits, and crash-safe fallback ensuring `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written.
- `tests/profiles.py`: Deterministic pure-Python generator for 12 independent scanner profiles across 6 adversarial clinical/physical regimes plus a separate counterfactual probe bank.
- `tests/worker.py`: Isolated subprocess executing the candidate submission (`/workspace/afa`) with only public scanner inputs (no access to `/tests` or ground-truth arrays). Records `attention_mask` contract tests, forward-hook counts on `StudyReader` submodules, counterfactual bias-perturbation readout, input/logit immutability hashes, determinism replay (profiles 0 and 7), and peak RSS (`VmHWM`).
- `tests/verify.py`: Independent grader verifying frozen file SHA-256 hashes, executing `worker.py` in a separate process (`timeout=540s`), computing independent float32 `RefReader` readouts, exact float64 `joint` histories, exact safety masks, and exact policy evaluation over all 18,321 histories.

### Hidden Test Families (9 Families, 26 Mandatory Cases)

| Family | Cases | Scope & Invariants Checked |
|---|---:|---|
| `integrity_and_readout` | 5 | SHA-256 integrity of frozen `reader.py`, `frozen.npy`, `__init__.py`, `environment.py`; worker execution; direct `Reader.attention_mask` contract (`None`, all 16 single-batch & 16-row multi-batch boolean masks); anti-bypass submodule forward hooks (`>= 625` evaluations on `to_patch_embedding`, `transformer`, `Attention`, `mlp_head`) + counterfactual `+1.25` bias-perturbation test; exact float32 readout (`<= 5e-5`) across all 12 profiles x 625 states. |
| `audit_safety_determinism_resources` | 5 | Exact `joint` audit (`<= 1e-13 + 1e-7 * |ref|`) across 12 x 18,321 x 27 entries; exact `0.0` probability on all forbidden actions (root termination, all-dropout release, per-population FN `> 0.16` / FP `> 0.20` release, repeated slots, over-deadline acquisitions including hypothetical over-time rows) + `[0, 1]` and row-sum `1e-9` check; input & logit immutability; determinism replay (`<= 1e-12`); peak RSS `<= 3072 MiB`. |
| `regime_window_recovery` | 2 | Profiles 0–1: severe opposing acoustic window impairment (`w=1` vs `w=2`) with probe-repositioning window recovery (`move`) and steep plane-switching duration overhead (`<= 1.018` per column). |
| `regime_high_dropout_fatigue` | 2 | Profiles 2–3: elevated clip dropout (`k=4`) and depth-dependent probe fatigue across `d=0..3` (`<= 1.018`). |
| `regime_multipop_risk_shift` | 2 | Profiles 4–5: extreme prevalence shift across referral populations `g=0,1,2` with population-specific active FN/FP safety barriers (`<= 1.018`). |
| `regime_deadline_overtime_cliff` | 2 | Profiles 6–7: tight hard scan deadline `limit` blocking depth-3/4 branches (16,788 hypothetical over-time rows) + steep `1.5x` overtime cliff beyond `regular` (`<= 1.018`). |
| `regime_ambiguous_conflicting_readout` | 2 | Profiles 8–9: prototype banks stressing `StudyReader` cross-view interactions with ambiguous code 3 and asymmetric plane/slot sensitivity (`<= 1.018`). |
| `regime_deep_lookahead_minimax` | 2 | Profiles 10–11: deep 3–4 step horizon with sharp 4-way budget coupling across all 3 populations requiring multi-step minimax randomization (`<= 1.018`). |
| `aggregate_binary_sla` | 4 | Unrounded arithmetic mean across all 12 profiles `<= 1.000` (and individual profile `<= 1.018`) for each of Col 0 (`E[|D-Y|]`), Col 1 (`P(D<2|Y=2)`), Col 2 (`P(R)`), and Col 3 (`E[T + 1.5 max(0, T - regular)]`). |

## 3. Discrimination Controls Matrix

All controls were run privately from `authoring/.../b-controls/` against the frozen `/tests/test.sh` inside the task container (`--cpus=2`, 2 BLAS/Torch threads).

| Control | Description | Reward | Cases Pass | Failed Families | Col 0 Mean | Col 1 Mean | Col 2 Mean | Col 3 Mean | Verify Sec | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_nop` | Untouched starter workspace | `0.0` | 3/26 | 9/9 | N/A | N/A | N/A | N/A | 1.88s | 504.3 MiB |
| `2_standalone_bypass` | Heuristic numpy readout bypassing `StudyReader` + exact joint/LP | `0.0` | 13/26 | 8/9 | N/A | N/A | N/A | N/A | 4.22s | 666.0 MiB |
| `3_decoupled_static` | Exact reader/joint/safety + fixed-order (`1->2->3->4`) minimax LP | `0.0` | 11/26 | 7/9 | 0.9223 | 0.4408 | **2.0574** | **1.3496** | 3.61s | 677.5 MiB |
| `4_strong_det_subg` | Exact reader/joint/safety + deterministic Bellman DP with 40-step exponentiated-gradient dual tuning | `0.0` | 11/26 | 7/9 | 0.8434 | 0.7947 | 0.5810 | **1.0961** | 10.48s | 672.8 MiB |
| `5_strong_avg_pop` | Exact reader/joint/safety + exact randomized LP optimizing average across `g` (ignoring minimax over `g`) | `0.0` | 13/26 | 7/9 | 0.8697 | 0.9965 | **1.1966** | 0.9107 | 6.12s | 683.6 MiB |
| `6_strong_rh_2step` | Exact reader/joint/safety + 2-step receding-horizon lookahead with 40-step dual tuning | `0.0` | 11/26 | 7/9 | 0.7742 | 0.7954 | 0.7185 | **1.0889** | 16.54s | 672.2 MiB |
| `0_blind_ref_lp` | Independent Role B blind reference minimax LP | `1.0` | 26/26 | 0/9 | 0.8099 | 0.8088 | 0.8100 | 0.8100 | 6.98s | 690.2 MiB |

Additional calibration baselines (`equal_weight_dp`, `depth2_truncated_lp`, and `no_move_static_window_lp`) also failed decisively (`0.0`, failing 11–12/12 profiles and 1–3 aggregate columns).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Harbor Run | Reward | Harbor Exceptions | Cases Pass | Worker Sec | Total Verify Sec | Peak RSS | Timeout Ratio (`600s / verify_sec`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | **`1.0`** | `0` | **26/26** | 3.852s | **5.7964s** | 687.57 MiB | **103.5x** (`>= 4x` required) |
| `nop` | **`0.0`** | `0` | 3/26 | 1.153s | 2.9954s | 504.30 MiB | — |

### Oracle Continuous SLA Headroom Table

| Column | Metric | Oracle 12-Profile Mean | Mean Limit | Mean Headroom | Oracle Max Profile | Profile Limit | Profile Headroom |
|---|---|---:|---:|---:|---:|---:|---:|
| Col 0 | `E[\|D - Y\|]` | `0.809865` | `1.000` | **19.01%** | `0.810000` | `1.018` | **20.43%** |
| Col 1 | `P(D < 2 \| Y = 2)` | `0.808841` | `1.000` | **19.12%** | `0.810000` | `1.018` | **20.43%** |
| Col 2 | `P(R)` | `0.810000` | `1.000` | **19.00%** | `0.810000` | `1.018` | **20.43%** |
| Col 3 | `E[T + 1.5 max(0, T - regular)]` | `0.810000` | `1.000` | **19.00%** | `0.810000` | `1.018` | **20.43%** |

All four binding continuous axes sit directly in the `15%–24%` headroom sweet spot (`19.0%–19.1%` mean headroom, `20.4%` profile headroom), while all 6 independent wrong controls (including 3 strong competent baselines) score `0.0` across 7–9 hidden families.
