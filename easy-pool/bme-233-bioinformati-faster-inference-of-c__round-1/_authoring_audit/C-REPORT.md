# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-233-bioinformati-faster-inference-of-c` (Round 1)

## Verdict Summary

- **Status**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Real-BME-Systems Verified**: `true`
- **Anonymity Clean**: `true`
- **Native Harbor 0.28.0 Receipts Verified**: `oracle = 1.0` (`27/27`, `63.405 s`, `295.79 MiB` RSS, `exception_info = null`), `nop = 0.0` (`2/27`, `exception_info = null`)
- **Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding Audit

| Check | Evidence Verified | Status |
|---|---|---|
| Publication Year (`2025–2026`) | `seed_spec.json`: `pub_year = 2026`, *Bioinformatics* (`10.1093/bioinformatics/btag511`) | PASS |
| Full-Text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists (`78,136` bytes) | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` exists, valid `%PDF-` (PDF v1.5) | PASS |
| `PROVENANCE.md` Section/Eq → Repo Mapping | Maps §2 Eq (1), §2.2.1 Eq (2), §2.2.2 Eq (3) & Prop 1, §2.2.3 Prop 2 Eq (4), §§3.1–3.2 to `src/demestats/sfs/{momints.py,migration.py,events/lift.py,events/admix.py}` and `loglik/sfs_loglik.py`, including Round 1 extension notes | PASS |
| Upstream Repo `HEAD` SHA | `git rev-parse HEAD` = `37b9b9e76196875deb391095cf8b1e0c1320a28f` (exact match to `seed_spec.json`) | PASS |
| Source Digest Correspondence | Verified local upstream `momints.py` (`a4ee6610...`) & `migration.py` (`e47e126d...`) match `PROVENANCE.md` and directly supply the 7 sparse finite-sample SFS operators + `lift_cm_aux` in `environment/sfs/operators.py` | PASS |
| Critical-Path Integration (`standalone-bypass == 0.0`) | `b-controls/out_ctrl2_standalone_bypass` verified `reward = 0.0` (`23/27`; caught on all `4/4` scaled-factor `lift_cm` anti-bypass checks) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-Visible Files (`instruction.md`, `environment/**`, `tests/**`, `task.toml`)**: Recursive case-insensitive grep for paper title, authors (`dilber`, `terhorst`), venue, DOIs (`10.1093`, `10.1101`, `btag511`, `586844`), bioRxiv/arXiv, `demestats`, `momi3`, `jthlab`, and GitHub/GitLab URLs returned **zero matches** across all agent-visible files and tests. (Private `solution/NOTICE` retains the upstream MIT copyright notice for redistribution and is never exposed to the agent.)
- **Environment & Host Leakage (`tasks/bme-233-bioinformati-faster-inference-of-c/**`)**: Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit

- **Authentic Biomedical Engineering Computation**: Implements a finite-sample two-population site-frequency-spectrum (SFS) continuous-migration ODE system grounded in the upstream `demestats`/`momi3` jackknife closure (`_downsample`, `_drift`, `_migration`, `_mutation`, `_ibis`, `_jackknife0`, `_jackknife`, `lift_cm_aux`), integrating multi-epoch log-linear effective population sizes and directed migration rates alongside exact 4-channel log-parameter sensitivities and truncated branch-length mixed derivatives, then constructing a reusable rank-$r$ tangent-space compressed event cache `(U, V, C, L, R)` satisfying weighted calibration/gauge, exact boundary segregating-mass conservation, and 6-cycle recurrent admixture-pulse replay accuracy across inherited variation, smoothed background contrast, and accumulated mutation.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, and enforces `PYTHONDONTWRITEBYTECODE=1`, `CUDA_VISIBLE_DEVICES=""`, and `OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2`.
  - Runs 100% offline deterministically on CPU (`gpus = 0`, no `docker-compose.yaml` required). Peak RSS `295.79 MiB` (`< 0.30 GiB` vs `3 GiB` cap), max threadpool threads `2`, determinism max abs diff `0.0`.
- **Oracle Integrity**: `solution/solve.sh` only copies `migration.py` and `lift.py` to `/workspace/sfs/` and executes `smoke.py`; neither module touches `/tests/`, mutates inputs, or shortcuts computation.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **No Shortcut / No Recipe Leak**: `CONTRACT.md` defines the physics, conventions, invariants, and replay scoring formulas cleanly without leaking optimization recipes (e.g., fixed conservation-subspace parameterization or Cholesky-preconditioned L-BFGS-B even-power homotopy). Optimizing shared rank-$r$ frames $(U, V)$ jointly under exact conservation, weighted calibration, and 6-horizon nonlinear pulse-replay minimax error is genuinely non-convex and non-self-fuzzable.
- **100% Contract Bounds & Fairness Verification**: Programmatically verified all 12 hidden panel histories (`PANEL_SPECS`), 4 edge/scale cases (`EDGE_SPECS`), and 4 auxiliary cases (`ep_ab1`, `ep_ab2`, `direct_pack`, `det1`) strictly obey every `CONTRACT.md` bound (`4 <= a,b <= 10`, `8 <= r <= min(18, floor(0.36 d))`, `1 <= rows <= 5`, `50 <= dt <= 1100`, `sum(dt) <= 3000`, `800 <= N <= 20000`, `1e-6 <= m <= 6e-4`, `1 <= k <= 12`).
- **Oracle Headroom (`>= 15%` across all binding continuous axes)**:
  - Panel `(6,6)` `r=16`: worst `0.3450` vs `0.445` (**+22.5%**)
  - Panel `(7,5)` `r=15`: worst `0.3954` vs `0.485` (**+18.5%**)
  - Panel `(4,8)` `r=15`: worst `0.6447` vs `0.780` (**+17.3%**)
  - Panel `(6,7)` `r=18`: worst `0.4893` vs `0.625` (**+21.7%**)
  - Pooled 12-history mean (all 5 channels): worst `0.4020` vs `0.480` (**+16.2%**)
  - Verifier runtime: `63.405 s` vs `580 s` compute / `600 s` timeout (`9.46×` margin; zero flaky host-load microbenchmarks).
- **Control Discrimination Matrix Verified from `b-controls/out_*/` Receipts**:
  - `ctrl1_nop`: `reward = 0.0` (`2/27`)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`23/27`; fails all `4/4` scaled-factor anti-bypass checks)
  - `ctrl3_decoupled_naive`: `reward = 0.0` (`14/27`; pooled max `13.1828`, fails all `12/12` panel histories)
  - `ctrl4_strong_competent`: `reward = 0.0` (`14/27`; genuinely competent 100-iter reverse-mode adjoint Riemannian smooth-max descent across all 6 horizons with exact conservation & weighted calibration/gauge; passes all 14 hard checks, fails all `12/12` panel histories across all 4 regimes with pooled max `3.4883`)
  - `ctrl5_r0_winner`: `reward = 0.0` (`9/27`; archived Round 0 `gpt-6.2-sol medium` winner fails conservation on all 17 cache checks and fails all `12/12` panel histories with pooled max `20.3729`)

---

## 5. Native Harbor 0.28.0 Receipts & Hidden-Assertion Ground-Truth Spot-Check

### Verified Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)
- **Oracle** (`bme-233-bioinformati-faster-infe__yW4XRSR`):
  - `task_checksum = 1e4c0f93cf01320e36194ef32a2953e885f06e43899415d0337da1de00a6df87`, timestamp `2026-12-30 20:44:10 +0800` (strictly post-edit of `verify.py`, `CONTRACT.md`, and `solution/lift.py`).
  - `verifier/reward.txt = 1.0`, `result.json` shows `verifier_result.rewards.reward = 1.0`, `reward_valid = true`, `exception_info = null`.
  - `verifier/results.json`: `27/27` passed across all 8 families (`integrity_and_antibypass` 7/7, `exact_dynamics_boundary_and_scale` 4/4, 4 panel families 12/12, `determinism_and_repeatability` 2/2, `pooled_replay_and_resources` 2/2).
- **Nop** (`bme-233-bioinformati-faster-infe__mgRRkb8`):
  - Same `task_checksum`, `verifier/reward.txt = 0.0`, `reward_valid = true`, `exception_info = null`, `verifier/results.json`: `2/27` passed, `25/27` failed cleanly.
- **Pinned Starter Files**: `diff -u` confirmed `tests/_pinned/{__init__.py,operators.py}` are byte-identical to `environment/sfs/{__init__.py,operators.py}` and match `STARTER_SHA256` in `tests/verify.py`.

### Ground-Truth Spot-Check of Tricky Hidden Assertions vs `CONTRACT.md`
1. **Weighted Calibration & Weighted Gauge (`tests/verify.py:244–276`)**: Exact orthogonal projection in weighted coordinates (`Qu = orth(D[c] U)`, `Qv = orth(E[c] V)`) yielding `Qu Qu^T W Qv Qv^T` for `c=0` and `Pu W + W Pv - Pu W Pv` for `c>0`, evaluated against candidate's own uncompressed `T_cand` (`<= 2e-8`), plus `U^T D[c]^2 L[c-1]` and `V^T E[c]^2 R[c-1]` (`<= 1e-8`). Matches `CONTRACT.md` verbatim.
2. **Boundary Column-Sum Conservation (`tests/verify.py:279`)**: `max|H.sum(axis=1) - T_ref.sum(axis=1)| <= 2e-8` sums over young row index `i` (axis 1) for every old state `j` (axis 2) and channel `c=0..4` against continuous `T_ref`. Matches `CONTRACT.md` verbatim.
3. **Admixture-Pulse Kernel & 6-Horizon Replay Metrics (`tests/verify.py:191–215, 307–366`)**: Binomial convolution `Binomial(k, 1-p+p*x) + Binomial(m-k, p*x)` for donor `A`/`B` with forward pulse schedule `(A,0.18), (B,0.32), (A,0.08), (B,0.24), (A,0.40)`, monomorphic states `(0,0)` and `(a,b)` dropped via `[1:-1, 1:-1]`, exact coupled recurrences for `(A_n, B_n)` with shared `F_ref`, smoothed background contrast `M_n[c] = B_n[0] B_n[c] / (B_n[0]^2 + (0.1 mean(B_n[0]))^2)`, and `sqrt(n)` / `2*sqrt(d)` normalizations. Matches `CONTRACT.md` verbatim.
4. **Continuous-Time ODE & Log-Parameter Sensitivity Signs (`tests/verify.py:124–174`)**: Forward-in-time `frac = u/dt` interpolates log-linearly from old (`row[2], row[4], row[6], row[8]`) to young (`row[1], row[3], row[5], row[7]`), drift `1/(4N)` has negative log-size derivative (`-c0*DA`, `-c1*DB`), migration `m` has positive log-rate derivative (`+c2*MAB`, `+c3*MBA`), and donor/recipient Kronecker placements match `CONTRACT.md` (`key 0` donor, `key 1` recipient). Verified exact.
