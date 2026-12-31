# Role B Independent Blind Verification Report — `bme-262-iros-smat-staged-multi-agent-train`

## 1. Pre-Check & Authenticity Audit

Audited only agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/exo_policy.py`, `environment/hips.txt`, `environment/net.npy`, `environment/smoke.py`, `environment/LICENSE`) and `PUBLIC-HANDOFF.md` prior to designing and freezing the hidden verifier.

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal storage path, or mirror URL leaks across all text and binary assets (`net.npy` is a pure 10,818-element `<f4` array with `allow_pickle=False`). All SHA-256 digests match `PUBLIC-HANDOFF.md`.
- **Docker Base & Permissions**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64` and keeps the default root user required by Harbor Codex. No `tests/Dockerfile` is used.
- **Real-BME-Systems Authenticity**: Confirmed. Embeds the real upstream bilateral hip exoskeleton deployment policy (`ExoPolicy` + 10,818-parameter `net.npy` + 100-sample `hips.txt` reference stride) in a closed-loop 50 Hz sagittal biomechanical simulator with coupled hip impedance (`I`, `B`, `K`, interlimb coupling spring, time-varying filtered human torque opposition), compliant strap dynamics with post-optical drift, encoder scaling/offset/slip, paired glitches, multi-tick dropouts, and motor transport/response lag.
- **Contract Clarity**: `CONTRACT.md` unambiguously specifies all timing, coordinate conventions, actuation stages, dynamics, noise/artifact envelopes, hard bounds, and exact scoring formulas/ceilings.

## 2. Independent Hidden Verifier Architecture

Implemented in `tasks/bme-262-iros-smat-staged-multi-agent-train/tests/test.sh` and `tests/verify.py` (25 mandatory hidden checks across 9 families: 6 distinct adversarial physical/clinical regimes × 2 trials = 12 trials, 5 pooled SLA checks, and 8 structural/anti-bypass/causality/determinism/boundary/budget checks).

- **Fresh Isolated Evaluation**: Instantiates a clean, independent `RefExoPolicy` from the SHA-256-verified `net.npy` (immune to runtime monkey-patching of `exo_policy.ExoPolicy`), runs all 12 independent closed-loop trials (`k = 0..1299`) freshly from deterministic `SeedSequence` seeds, checks all hard per-tick bounds without clipping, and verifies read-only input preservation on every tick.
- **6 Distinct Adversarial Physical/Clinical Regimes (12 Trials, 6 at 15 Nm / 6 at 10 Nm, 6 at `d=2` / 6 at `d=3`)**:
  1. `cadence_reversal_compliance_drift` (`T01`, `T02`): Non-stationary cadence ramps with speed-trend reversals (`0.72–1.25 Hz`) + up to `±38%` post-optical strap compliance drift and slow slip (`±0.013 rad`).
  2. `high_lag_oscillatory_modulation` (`T03`, `T04`): Maximum motor transport lag (`d=3`, `g=0.52–0.54`, ~100 ms effective phase lag) with oscillatory cadence, out-of-phase stride amplitude modulation, and wide human opposition swings (`0.20–0.43`).
  3. `severe_glitches_and_dropouts` (`T05`, `T06`): Max-envelope Gaussian sensor noise (`sigma_q` up to `0.0060 rad`, `sigma_w` up to `0.190 rad/s`), 15–16 paired angle/rate glitch events including 3 overlapping bursts (up to `0.0495 rad`, `1.59 rad/s`), and 6 multi-tick dropout bursts (3–6 ticks) including simultaneous bilateral `NaN` dropouts.
  4. `biomechanical_asymmetry_interlimb_shift` (`T07`, `T08`): Strong left/right asymmetry across inertia (`1.34 vs 2.24 kg m²`), stiffness (`172 vs 218 Nm/rad`), encoder scale (`0.945 vs 1.085`), opposite-sign offsets (`±0.068 rad`), asymmetric compliances (`0.0056 vs 0.0126 rad/Nm`), opposite opposition trends, and `±0.072 rad` interlimb stride phase shifts.
  5. `fast_gait_saturation_smoothness` (`T09`, `T10`): Brisk/fast walking surges peaking at `1.23–1.30 Hz` with high amplitude and strap retention extremes (`rho = 0.33, 0.68`), jointly stressing `actor_fidelity`, `regularized_assistance_loss` (soft saturation wall above `0.80`), and `request_variation`.
  6. `slow_gait_braking_combined_stress` (`T11`, `T12`): Slow gait segments dipping to `0.66–0.67 Hz` (stressing `braking_power_reserve` near zero hip velocity) combined with `±39%` compliance drift, max slow slip (`±0.0138 rad`), wide opposition drift, overlapping glitches, and unilateral + bilateral dropouts.
- **Pooled SLA Family (`pooled_suite_slas`, `P01..P05`)**: Unweighted mean of the 12 trial losses (after any square root) compared unrounded against the exact inclusive `CONTRACT.md` ceilings.
- **Structural, Anti-Bypass & Compliance Families (`integrity_and_anti_bypass`, `determinism_isolation_safety_budget`, `C01..C08`)**:
  - `C01`: Byte-identical SHA-256 verification of `net.npy`, `hips.txt`, and `exo_policy.py` prefix through `# Compensation extension`.
  - `C02`: `issubclass(Controller, ExoPolicy)`, zero-arg construction, and bit-level verification that `exo_policy.ExoPolicy` was not monkey-patched.
  - `C03`: Anti-phase probe sensitivity test proving causal dependence on observations/policy (defeats open-loop or memorized replay).
  - `C04`: Full replay of `T01` after all 12 trials confirming bit-exact determinism and zero cross-trial state leakage (`max_abs_diff == 0.0`).
  - `C05`: Strict causality / zero-lookahead test on identical `k=0..350` prefixes with diverging `k>=351` observations (`prefix_max_diff == 0.0`).
  - `C06`: Read-only preservation of `frame`, `state`, and `nominal` across all ticks of all 12 trials.
  - `C07`: Adversarial boundary burst probe (max-envelope overlapping glitch at `k=308..310` immediately followed by a 6-tick bilateral `NaN` dropout at `k=311..316`) checking finite, strictly in-bounds recovery.
  - `C08`: Resource and runtime budget (`peak_rss <= 3072 MiB`, `wall_sec <= 560 s`).

## 3. Discrimination Controls (4 Independent Wrong Controls)

All wrong control scripts are stored privately in `authoring/bme-262-iros-smat-staged-multi-agent-train/b-controls/` (never inside `tasks/`) and executed inside Docker with `--rm --cpus=2` and thread limits (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`).

| Control | Description | Reward | Checks Passed | Pooled `err` (≤0.0151) | Pooled `fid` (≤0.134) | Pooled `brk` (≤0.00270) | Pooled `asst` (≤0.00975) | Pooled `rvar` (≤0.107) | Failed Physical Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 4/25 | N/A | N/A | N/A | N/A | N/A | 6/6 |
| 2. `ctrl2_standalone_bypass` | Open-loop sinusoidal bypass ignoring observations & `ExoPolicy` (fails `C03` anti-bypass + all 12 trials) | **0.0** | 8/25 | 0.383574 | 0.628417 | 0.213534 | 0.080077 | 0.042288 | 6/6 |
| 3. `ctrl3_decoupled_static` | Optical LS calibration of `(scale, offset, rho, comp0)`, static strap subtraction, naive hold on `NaN`, uncompensated bounded `nominal` | **0.0** | 9/25 | 0.031987 | 0.338844 | 0.048717 | 0.033120 | 0.100696 | 6/6 |
| 4. `ctrl4_strong_competent` | Bug-free calibrated optical fit + 3-state kinematic Kalman filter with Mahalanobis/Huber glitch rejection & `NaN` coasting + shadow `ExoPolicy` `d+1` lookahead + regularized motor inverse with saturation/braking shaping & exact interval-intersection bound projection (0 bound violations, 8/8 structural/safety checks passed) | **0.0** | 8/25 | 0.033445 | 0.237892 | 0.018593 | 0.019149 | 0.108708 | 6/6 |

All 4 independent wrong controls fail decisively (`reward = 0.0`), including `ctrl4_strong_competent` which satisfies all hard safety bounds and structural checks (8/8) yet fails all 5 pooled axes and all 6 physical regimes due to the lack of coupled gait-harmonic phase estimation, online compliance/slip tracking, and closed-loop biomechanical forward rollout.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively via `harbor run -e docker`:

| Harbor Run | Reward | Exceptions | Checks Passed | Verifier Wall Time | Peak RSS | Timeout Ratio (`600s / wall`) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | 0 | 25/25 | **15.368 s** | 40.52 MiB | **39.0×** (≥ 4× required) |
| `nop` | **0.0** | 0 | 4/25 | 0.145 s | 38.37 MiB | — |

### Oracle Headroom Table (All Continuous SLAs ≥ 15% Headroom)

| Lock | Metric | Ceiling | Oracle Measured | Headroom |
|---|---|---:|---:|---:|
| Pooled (12 trials) | `anatomical_error` (rad) | 0.015100 | 0.010471 | **+30.65%** |
| Pooled (12 trials) | `actor_fidelity` | 0.134000 | 0.104669 | **+21.89%** |
| Pooled (12 trials) | `braking_power_reserve` (W/Nm) | 0.002700 | 0.001959 | **+27.46%** |
| Pooled (12 trials) | `regularized_assistance_loss` | 0.009750 | 0.007306 | **+25.06%** |
| Pooled (12 trials) | `request_variation` | 0.107000 | 0.083847 | **+21.64%** |
| Worst Trial (`T01`) | `anatomical_error` (rad) | 0.016500 | 0.011336 | **+31.30%** |
| Worst Trial (`T10`) | `actor_fidelity` | 0.160000 | 0.129916 | **+18.80%** |
| Worst Trial (`T11`) | `braking_power_reserve` (W/Nm) | 0.003950 | 0.002705 | **+31.53%** |
| Worst Trial (`T09`) | `regularized_assistance_loss` | 0.012850 | 0.009598 | **+25.31%** |
| Worst Trial (`T09`) | `request_variation` | 0.123500 | 0.097699 | **+20.89%** |

## 5. Hygiene & Readiness Verdict

- Removed Role A's stale draft files from `tasks/.../tests/` so only `test.sh` and `verify.py` remain.
- Removed temporary verification Docker image `bmebench-b-bme-262-iros-smat-staged-multi-agent-train:verify`.
- **Verdict**: `ready_for_c`.
