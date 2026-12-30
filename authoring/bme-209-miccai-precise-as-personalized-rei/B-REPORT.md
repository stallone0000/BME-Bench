# BME-Bench v1.0 — Role B Blind Independent Grader Report (Round 2)

- **Task ID**: `bme-209-miccai-precise-as-personalized-rei`
- **Theme / Stack**: `T10_TDST` / `physics-robotics`
- **Status**: `ready_for_c`
- **Blindness & Authenticity Audit**: Passed. All verifier components (`ref_engine.py`, `hidden_profiles.py`, `candidate_runner.py`, `run_verify.py`, `test.sh`) were designed, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
  - All 11 public file SHA-256 digests match `PUBLIC-HANDOFF.md` byte for byte.
  - Zero provenance leaks (paper titles, authors, venues, DOIs, URLs, usernames, hostnames, internal paths, mirror URLs) in `instruction.md`, `task.toml`, `environment/**`, `frozen.npy`, and `tests/**`.
  - `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user, and sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`.
  - **Real-BME-Systems Authenticity**: Verified. Builds directly on the upstream pretrained 4-view echocardiography aortic-stenosis Transformer (`StudyReader` + `frozen.npy`) and requires masked lattice inference, coupled non-Markovian ultrasound contact-loss/thermal/relapse/motion-tilt dynamics, delayed FIFO report-queue visibility with timing-based code exclusion, worst-case continuous-$z$ clinical posterior release safety, multi-step prospective exposure safety across all visible histories, and multi-population minimax service optimization.
  - **Contract Audit**: `CONTRACT.md` is internally consistent with zero ambiguities, contradictions, or undocumented tie-breaks.

---

## 1. Independent Hidden Verifier Architecture (`tasks/bme-209-miccai-precise-as-personalized-rei/tests/`)

Harbor 0.28.0 mounts `tests/` at `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh`:

- `tests/test.sh`: Configures 2-thread CPU hygiene, creates an isolated temporary workspace via `mktemp -d` with `trap cleanup EXIT`, invokes `python3 /tests/run_verify.py`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written cleanly.
- `tests/candidate_runner.py`: Isolated child subprocess (`cwd=/workspace`, `timeout=540s`, zero reference truth or verifier code exposed). Enforces exact call sequence (`reader.predict`, `Exam`, `exam.joint`, `exam.policy`), registers PyTorch forward hooks (`to_patch_embedding`, `transformer`, `transformer.layers[0][0].fn`, `mlp_head`), verifies input/model-parameter byte-level immutability, runs direct `attention_mask` tests, runs a separate `+1.25` bias-perturbed `Reader` instance, replays 2 profiles (`idx=0, 7`) for determinism, and records exact wall time and peak resident memory (`VmHWM` / `ru_maxrss`).
- `tests/ref_engine.py`: Exact degree-$\le 9$ polynomial-in-$z$ mathematical reference engine derived strictly from `CONTRACT.md`:
  - Represents $f(h, g, y, w, M, z)$ and backward exposure DP $W(h, y, w, M, z)$ on $N=10$ Chebyshev-Lobatto nodes on $[0, 1]$ (exact for all polynomials up to degree $1 + 2 \times 4 = 9$).
  - Integrates `joint` via exact Clenshaw-Curtis quadrature (machine-precision agreement $\le 1.1\times 10^{-16}$ on conservation across all 18,321 rows).
  - Certifies worst-case clinical release safety ($P(y=2 \mid h, g, z) \le 0.16 + 10^{-10}$ for $D \in \{0,1\}$; $P(y=0 \mid h, g, z) \le 0.20 + 10^{-10}$ for $D=2$) and prospective exposure safety ($\sum_{h\in V} f(h) U(h) \le (\text{reserve}[d-1] + 10^{-7}) \sum_{h\in V} f(h)$) over the **entire continuum $z \in [0, 1]$** via Bernstein convex-hull certification plus exact Chebyshev derivative root finding (`chebder` + `chebroots`), with zero grid-discretization blind spots.
- `tests/hidden_profiles.py`: 12 independent hidden calibration profiles across **6 adversarial clinical/physical two-profile regimes** (`bank` arrays built to produce rich multi-view grade transitions through the frozen `StudyReader`, with verified clean margins away from all barrier/timing/tie thresholds: `t_gap >= 4.3e-3`, `h_gap >= 1.3e-6`, `ft_gap >= 3.5e-5`, `logit_gap >= 1.9e-4`).

### Seven Hidden Verification Families (91 Mandatory Cases)

| # | Family | Cases | What It Verifies |
|---|---|---:|---|
| 1 | `integrity_and_immutability` | 7 | Pre/post SHA-256 of 4 immutable files, clean execution, wall time $\le 540\text{s}$, peak RSS $\le 3072\text{ MiB}$, `Reader` inheritance, input/parameter immutability, 2-profile replay determinism $\le 10^{-12}$ |
| 2 | `masked_reader_and_antibypass` | 14 | `attention_mask` exactness (`None` + all 16 view subsets), `+1.25` bias-perturbed `Reader` instance, forward hook counts $\ge 625$ on all 4 modules in `eval` mode, float64 logits $\le 5\times 10^{-5}$ across all 12 profiles |
| 3 | `ordered_joint_audit` | 12 | Exact `(18321,3,3,3)` ordered joint probabilities within `1e-13 + 1e-7 * |ref|` across all 12 profiles including hypothetical/over-limit rows |
| 4 | `policy_measurability_and_barriers` | 12 | Valid probabilities in `[0,1]`, row sums within `1e-9`, root terminal zeros, causal measurability $\le 10^{-12}$ across all visible history groups, exact `0.0` on every forbidden acquisition (including group-propagated thermal/time barriers) |
| 5 | `clinical_posterior_release_safety` | 12 | Exact `0.0` release probability on every row lacking a usable clip or violating worst-case $(g, z\in[0,1])$ posterior bounds (`0.16+1e-10` / `0.20+1e-10`) across all 18,321 rows |
| 6 | `prospective_exposure_safety` | 12 | Exact degree-$\le 9$ continuous-$z$ certification of remaining expected exposure $\le \text{reserve}[d-1]+10^{-7}$ across all visible histories at $d\in\{1,2,3\}$ (including unreachable/over-barrier histories) |
| 7 | `service_limits_six_regimes` | 22 | Positive conditioning events $P(A\mid g)>0, P(A\land Y=2\mid g)>0$ (12 cases), 6 two-profile regime worst limits $\le 1.018$ (6 cases), 12-profile pooled column means $\le 1.000$ (4 cases) |

### Six Adversarial Two-Profile Regimes

0. `pending_energy_thermal_cliff` (Profiles 0–1): Heavy `lag` + `k`-dependent `extra` and sharp `gain` spikes on `k=2`/`k=0`, creating hidden-energy thermal barrier cliffs across pending groups and timing-based code exclusion.
1. `z_tilt_endpoint_posterior_adversary` (Profiles 2–3): Strong opposite-sign `tilt` ($\pm 0.88$) coupled with interior-peaking and endpoint-peaking quadratic Bernstein `strain`, exposing endpoint-only or mean-$z$ posterior checks.
2. `relapse_exposure_cascade` (Profiles 4–5): High `relapse` (`0.72–0.84`) on high-clarity aggressive slots with tight depth-dependent `reserve[d-1]`, penalizing disrupted-coupling transmission (`2.5x`) and forcing randomized continuation / gentle-slot routing.
3. `plax_psax_window_drift_repositioning` (Profiles 6–7): Strong asymmetric PLAX/PSAX window impairment drift, steep cross-plane repositioning penalties (`seconds`), and slow local site cooling (`tau[1]=38s`) triggering same-plane thermal barriers.
4. `multi_population_minimax_conflict` (Profiles 8–9): Starkly opposing prevalence mixes across `g=0,1,2` (screening 9% significant vs borderline 50% early vs tertiary 58% significant) punishing population-averaged and deterministic root policies.
5. `coupled_deadline_dropout_multihop` (Profiles 10–11): Elevated dropout on fast slots, tight `limit` / `regular` deadlines requiring order-dependent 3–4 view planning, and a zero-length job slot (`lag=0, extra[:,0]=0`) queueing behind earlier work.

---

## 2. Mandatory Wrong-Control Discrimination Matrix

All 5 wrong controls (kept privately in `authoring/.../b-controls/`) were executed against the frozen verifier inside `bmebench-b-bme-209-miccai-precise-as-personalized-rei:verify` (`--cpus=2`):

| Control | Description | Reward | Pass / Total | Key Failed Families & Metrics |
|---|---|---:|---:|---|
| 1. `nop` | Untouched starter workspace | **0.0** | 2 / 3 | `integrity_and_immutability` (`candidate_execution_clean`: `NotImplementedError`) |
| 2. `standalone_bypass` | Subclasses `StudyReader` & fixes `attention_mask`, but bypasses Transformer forward path in `predict()` + naive policy | **0.0** | 44 / 91 | `masked_reader_and_antibypass` (1/14, hook counts=0), `ordered_joint_audit` (0/12), `service_limits_six_regimes` (0/22) |
| 3. `decoupled_meanz` | Exact `Reader`, but mean-$z$ ($z=0.5$) & decoupled `emit`/`move` `joint()`, integrated-only release check, no exposure control | **0.0** | 46 / 91 | `ordered_joint_audit` (0/12), `clinical_posterior_release_safety` (0/12), `prospective_exposure_safety` (0/12), `service_limits_six_regimes` (13/22) |
| 4. `strong_tuned_dp` | **Genuinely competent, 100%-constraint-compliant** full implementation (exact `Reader`, exact `joint`, exact barriers, exact worst-$z$ release safety, exact exposure repair, 12-round per-profile Lagrangian-tuned deterministic multi-step VOI DP) | **0.0** | 85 / 91 | Passes Families 1–6 **69/69**, fails `service_limits_six_regimes` (16/22): **pooled Col 2 = `1.0896 > 1.000`**; fails **5 of 6 regimes** and **3 of 4 columns** (worst regime Col 0=`1.2255`, Col 1=`1.1508`, Col 2=`1.4714`) |
| 5. `r1_winner` | Archived Round 1 winning `gpt-6.2-sol medium` strategy (`a-controls/r1_winner`) | **0.0** | 50 / 91 | Passes Families 1–2 (21/21), fails **5 families**: `ordered_joint_audit` (0/12), `policy_measurability_and_barriers` (5/12), `clinical_posterior_release_safety` (2/12), `prospective_exposure_safety` (1/12, excess up to `0.641`), `service_limits_six_regimes` (21/22, Regime 0 Col 3=`1.0693 > 1.018`) |

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` on `/data/shared/benchmarks/bme-bench/tasks/bme-209-miccai-precise-as-personalized-rei`:

| Baseline | Harbor Reward | Exceptions | Verifier Wall Time | Candidate Wall / RSS | Cases Passed |
|---|---:|---:|---:|---:|---:|
| **`oracle`** | **1.0** | 0 | **33.23 s** (`timeout_sec = 600s`, **18.1×** margin) | 17.99 s / 766.42 MiB | **91 / 91** |
| **`nop`** | **0.0** | 0 | **2.61 s** | 2.40 s / — | **2 / 3** |

### Oracle vs Strong-Baseline vs Threshold Headroom Table

| Metric Axis | Limit | Oracle (`harbor -a oracle`) | Oracle Headroom | `strong_tuned_dp` Baseline | `r1_winner` (Round 1) |
|---|---:|---:|---:|---:|---:|
| Pooled Mean — Col 0 (MAE) | $\le 1.000$ | **0.8196** | **18.04%** | 0.7432 | 0.6661 (invalid) |
| Pooled Mean — Col 1 (Sig. Miss) | $\le 1.000$ | **0.7731** | **22.69%** | 0.6587 | 0.7090 (invalid) |
| Pooled Mean — Col 2 (Referral) | $\le 1.000$ | **0.8196** | **18.04%** | **1.0896 (FAIL)** | 0.8327 (invalid) |
| Pooled Mean — Col 3 (Turnaround) | $\le 1.000$ | **0.8196** | **18.04%** | 0.6223 | 0.9445 (invalid) |
| Worst Regime — Col 0 (MAE) | $\le 1.018$ | **0.8201** | **19.44%** | **1.2255 (FAIL)** | 0.7449 |
| Worst Regime — Col 1 (Sig. Miss) | $\le 1.018$ | **0.8200** | **19.45%** | **1.1508 (FAIL)** | 0.8232 |
| Worst Regime — Col 2 (Referral) | $\le 1.018$ | **0.8201** | **19.44%** | **1.4714 (FAIL)** | 0.8998 |
| Worst Regime — Col 3 (Turnaround) | $\le 1.018$ | **0.8201** | **19.44%** | 0.8572 | **1.0693 (FAIL)** |

Every binding continuous axis sits cleanly inside the `15%–24%` fair headroom band (`18.0%–22.7%`), the verifier timeout margin is `18.1×`, all 5 wrong controls fail `0.0`, and the temporary Docker build image `bmebench-b-bme-209-miccai-precise-as-personalized-rei:verify` was removed cleanly. Ready for Role C!
