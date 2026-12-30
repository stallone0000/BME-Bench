# Role B Independent Verifier Report — `bme-233-bioinformati-faster-inference-of-c`

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible artifacts (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected strictly blind to `solution/` prior to designing and freezing `tests/`.

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, hostnames, usernames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. All 9 public file SHA-256 checksums match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container Hygiene**: `environment/Dockerfile` uses the authorized `bmebench-base-compbio-gpu:arm64` base image, retains default root user for Harbor Codex compatibility, and pins `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Verified. The task restores the continuous-migration finite-sample SFS event engine (`lift_cm`) and its weighted tangent-space rank-$r$ spectrum cache (`pack`) directly atop the supplied sparse finite-sample coalescent/jackknife operators (`sfs/operators.py`, `lift_cm_aux`) and wrapper (`sfs/__init__.py`, `evaluate`).
- **Contract Clarity**: `CONTRACT.md` is unambiguous across coordinates, age/forward-time clocks, log-linear intra-epoch interpolation, operator assembly, first-order log-parameter sensitivities, ascertainment panel weights, gauge orthogonality, weighted Frobenius calibration, background-subtracted sensitivity channels $M[c]$, and quantitative locks ($\le 0.720$ per-history max, $\le 0.560$ 12-history arithmetic mean).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

The frozen Harbor 0.28.0 main-container verifier consists of:
- `tests/test.sh`: Fail-closed wrapper (`chmod +x`), enforces 2-thread caps and 580 s timeout (`verifier.timeout_sec = 600.0`), isolates execution in a `mktemp -d` sandbox cleaned via `trap cleanup EXIT`, and always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/pinned_sfs/__init__.py` & `tests/pinned_sfs/operators.py`: Byte-exact pinned copies of the service wrapper and sparse operator builder loaded into the fresh sandbox alongside ONLY the candidate's `/workspace/sfs/migration.py` and `/workspace/sfs/lift.py`.
- `tests/hidden_ref.npz`: Metadata-clean (uniform `1980-01-01` timestamps) compressed archive storing the 12 independent hidden demographic histories, deterministic `[0, 1]` probes ($k \in \{1,\dots,12\}$), and ground-truth reference $(T_{\text{ref}}, F_{\text{ref}})$ computed via 6th-order Magnus (3-point Gauss-Legendre) with exact `scipy.linalg.expm_frechet` sensitivities (`max_h=5.0, min_steps=48`).
  - **Reference Solver Verification**: Step-doubling (`max_h=10` vs `max_h=5`) confirmed worst-case relative difference $\le 8.8 \times 10^{-13}$ on $T$ and $\le 4.6 \times 10^{-10}$ (true $h^6$ error $< 10^{-11}$) on $F$ across all 12 histories. Independent full-state $(a+1)(b+1)$ `scipy.integrate.solve_ivp(method="DOP853", rtol=1e-12, atol=1e-14)` + complex-step differentiation cross-checked $T$ to $7.3 \times 10^{-14}$ and $F[0]$ to $2.7 \times 10^{-12}$.
- `tests/grade.py`: Executes **49 deterministic test cases across 9 families**:
  1. `integrity_and_isolation` (3 cases): verifies `migration.py` and `lift.py` exist, are regular files, differ from starter stubs; verifies workspace `__init__.py` and `operators.py` are intact; imports from the isolated sandbox and verifies zero monkey-patching of `sfs.evaluate` or `sfs.operators.lift_cm_aux`.
  2. `anti_bypass_real_operators` (4 cases):
     - `aux_operator_provenance_mutation_scaling`: scales `aux["mut"]` by `2.3` and verifies $T$ is invariant and $F$ scales by `2.3` within $2\times 10^{-8}$.
     - `aux_operator_provenance_drift_mig_perturbation`: scales `aux["drift"]["A"]` by `1.37` and `aux["mig"][("A","B")]` by `0.63`, comparing against freshly solved Magnus-6 reference for the perturbed `aux` within $2\times 10^{-8}$.
     - `input_immutability`: confirms `epochs`, `probes`, `transfer`, `branch`, and `aux` sparse data are untouched.
     - `determinism_and_order_independence`: evaluates interleaved histories and confirms identical outputs within $10^{-12}$.
  3. **Six Distinct Adversarial Demographic Regimes (12 Scored Histories $\times$ 3 checks = 36 cases)**:
     - `regime_1_asymmetric_bottleneck`: `R1a_bottle_6x6_r8` `(6,6) r=8`, `R1b_bottle_8x8_r10` `(8,8) r=10` (10–15x asymmetric exponential collapse/expansion).
     - `regime_2_reversing_migration_pulses`: `R2a_migrev_7x7_r9` `(7,7) r=9`, `R2b_migrev_9x9_r12` `(9,9) r=12` (abrupt directional gene-flow reversals across 3 epochs).
     - `regime_3_unbalanced_sample_sizes`: `R3a_unbal_4x10_r9` `(4,10) r=9`, `R3b_unbal_10x5_r9` `(10,5) r=9` (breaks A/B symmetry, tests non-square ascertainment grids and Kronecker ordering).
     - `regime_4_high_dim_tight_compression`: `R4a_highd_10x10_r12` `(10,10) d=119 r=12`, `R4b_highd_9x10_r11` `(9,10) d=108 r=11` (maximum-dimension stiff compression).
     - `regime_5_five_epoch_discontinuous`: `R5a_5ep_6x8_r8` `(6,8) r=8`, `R5b_5ep_8x6_r8` `(8,6) r=8` (5 epochs with isolation $m \sim 2\times 10^{-6}$ and secondary contact jumps).
     - `regime_6_boundary_rank_single_epoch_ramp`: `R6a_1ep_4x4_r4` `(4,4) d=23 r=4` (minimum rank $r=4$), `R6b_1ep_5x5_r6` `(5,5) r=6` (single-epoch 1080-gen strong continuous exponential ramp).
     - Each history runs 3 checks: `ode_exact_*` ($T, F, P, Q$ within $2\times 10^{-8}(1+|x|)$), `cache_consistency_*` (orthonormality $\le 10^{-8}$, $\sigma_{\min}(C[0]) \ge 10^{-8}$, weighted gauge orthogonality $\le 10^{-8}$, weighted Frobenius calibration $\le 2\times 10^{-8}$), and `peak_lock_*` (all 5 channels $\le 0.720$).
  4. `pooled_quantitative_locks_and_resources` (6 cases): 5 pooled 12-history channel means (`<= 0.560`) + peak RSS (`< 3 GiB`) and runtime (`< 580 s`) budget.

---

## 3. Discrimination Wrong-Control Matrix (`b-controls/`)

All 5 wrong controls (stored privately under `authoring/bme-233-bioinformati-faster-inference-of-c/b-controls/`) were executed against the frozen verifier inside Docker (`--cpus=2`, 2-thread caps):

| Control | Description | Pass / Total | Failed Families | Channel Means (limit `0.560`) | Channel Maxes (limit `0.720`) | Reward |
|---|---|---:|---:|---|---|---:|
| `1_nop` | Untouched starter workspace | 3 / 49 | 9 / 9 | N/A | N/A | **0.0** |
| `2_standalone_bypass` | Exact ODE + full 9-channel minimax, ignores supplied `aux` operators | 47 / 49 | 1 / 9 (`anti_bypass_real_operators`) | `[0.475, 0.443, 0.445, 0.410, 0.410]` | `[0.580, 0.552, 0.528, 0.530, 0.497]` | **0.0** |
| `3_decoupled_no_bg_minimax` | Exact ODE + exact calibration + peak minimax on 5 raw channels only (ignores $M[c]$ background subtraction) | 33 / 49 | 7 / 9 (all 6 regimes + pooled) | `[0.283, 14.573, 14.555, 0.900, 0.596]` | `[0.456, 21.979, 21.085, 4.028, 1.085]` | **0.0** |
| `4_strong_frob_reweight` | **Strong competent baseline**: exact Magnus-6 ODE + exact calibration + iteratively channel-reweighted full analytic-gradient L-BFGS Frobenius L2 over all 9 channels incl. $M[c]$ | 33 / 49 | 7 / 9 (all 6 regimes + pooled) | `[0.864, 0.943, 0.916, 0.844, 0.779]` | `[1.148, 1.199, 1.223, 1.138, 0.994]` | **0.0** |
| `5_weighted_svd_T0` | Exact ODE + weighted SVD of $D[0]T[0]E[0]$ + exact calibration | 33 / 49 | 7 / 9 (all 6 regimes + pooled) | `[0.404, 9.828, 10.035, 8.855, 8.352]` | `[0.759, 15.486, 14.573, 15.107, 12.955]` | **0.0** |
| `0_blind_minimax_sanity` | Role B independent 150-iter smooth-max L-BFGS prototype (blind reference check) | 49 / 49 | 0 / 9 | `[0.475, 0.443, 0.445, 0.410, 0.410]` | `[0.580, 0.552, 0.528, 0.530, 0.497]` | **1.0** |

Notice that even Control 4 (`4_strong_frob_reweight`, a bug-free, full-featured iteratively channel-reweighted 9-channel analytic-gradient Frobenius L2 solver) fails **11 of 12** histories across **all 6 demographic regimes** and fails **all 5** pooled channel means (`0.779–0.943` vs `0.560`) and **all 5** channel maxes (`0.994–1.223` vs `0.720`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Harbor Reward | Exceptions | Pass / Total | Verify Time | Peak RSS | Timeout Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | 0 | **49 / 49** | **15.674 s** (total job 31 s) | **190.56 MiB** (limit 3072 MiB) | **38.3×** (`600 s / 15.67 s`) |
| `nop` | **0.0** | 0 | **3 / 49** | **0.224 s** (total job 13 s) | **58.71 MiB** | N/A |

### Oracle Continuous SLA Headroom Table

| Channel | Oracle 12-History Mean | Mean Limit | Mean Headroom | Oracle Worst-History Max | Max Limit | Max Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Ch 0 (Value) | `0.3105` | `0.560` | **44.55%** | `0.5459` | `0.720` | **24.18%** |
| Ch 1 ($\log N_A$) | `0.3089` | `0.560` | **44.83%** | `0.5450` | `0.720` | **24.31%** |
| Ch 2 ($\log N_B$) | `0.3091` | `0.560` | **44.81%** | `0.5445` | `0.720` | **24.37%** |
| Ch 3 ($\log m_{A\to B}$) | `0.3047` | `0.560` | **45.59%** | `0.5444` | `0.720` | **24.39%** |
| Ch 4 ($\log m_{B\to A}$) | `0.3045` | `0.560` | **45.63%** | `0.5429` | `0.720` | **24.59%** |

- **Oracle ODE worst relative error**: `1.65e-9` (tolerance `2e-8`, **12× margin**).
- **Oracle cache consistency**: `orth = 1.44e-15` (tol `1e-8`), `gauge = 2.73e-16` (tol `1e-8`), `calib_cand = 3.42e-16` / `calib_ref = 4.52e-12` (tol `2e-8`), `min smin(C[0]) = 6.96e-3` (min `1e-8`).

---

## 5. Verdict

**`ready_for_c`**: The task is authentic, anonymous, unambiguous, cleanly discriminates against all 5 wrong controls (including an iteratively channel-reweighted 9-channel L-BFGS Frobenius baseline and a standalone `aux`-bypass control), and passes the blind native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` verification with zero exceptions, `15.674 s` oracle runtime (`38.3×` timeout headroom), `190.56 MiB` peak RSS, and `24.18%–24.59%` oracle headroom on the binding max-score SLA (`44.55%–45.63%` on pooled mean).
