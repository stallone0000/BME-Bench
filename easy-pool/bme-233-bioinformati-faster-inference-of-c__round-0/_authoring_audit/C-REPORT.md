# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-233-bioinformati-faster-inference-of-c`

## 1. Executive Verdict

- **Decision**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**
- **Harbor 0.28.0 Verified Receipts**: `oracle = 1.0` (`49/49` pass, `15.674 s`, `190.56 MiB` RSS, `exception_info: null`) | `nop = 0.0` (`3/49` pass, `0.224 s`, `exception_info: null`)

---

## 2. Itemized Hard-Reject Gate Audit

### Gate 1 — Strict Full-Text 2025–2026 Paper + Official Repo Grounding & Anonymity

| Check | Result | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2026` (*Bioinformatics*, DOI `10.1093/bioinformatics/btag511`). |
| `paper.pdf` valid & `paper.txt >= 14,000` chars | **PASS** | `paper.pdf`: valid PDF 1.5, 32 pages, 724,009 bytes (`pdfinfo`). `paper.txt`: 78,136 bytes. |
| `PROVENANCE.md` section/eq -> repo file mapping | **PASS** | Maps §§2, 2.2.1–2.2.4, Eqs (1)–(4), Propositions 1–2, §§3.1–3.2 to `src/demestats/sfs/{momints.py,migration.py,events/lift.py}` and `loglik/sfs_loglik.py`, with exact SHA-256 checksums verified locally against `upstream-repo/` (`a4ee6610...` for `momints.py`, `e47e126d...` for `migration.py`). |
| `upstream-repo/` exact `head_sha` & critical-path integration | **PASS** | `git rev-parse HEAD` = `37b9b9e76196875deb391095cf8b1e0c1320a28f` (exact match). `environment/sfs/operators.py` directly adapts the seven upstream finite-sample coalescent/jackknife sparse operators + `lift_cm_aux`; `2_standalone_bypass` verified `0.0` reward (`47/49`, fails both `aux` provenance perturbation tests). |
| Day-1 anonymity (zero paper/repo leaks in agent-visible & `tests/`) | **PASS** | Case-insensitive regex scan across `instruction.md`, `task.toml`, `environment/**`, `tests/{test.sh,grade.py,pinned_sfs/**}` returned zero matches for authors, title, venue, DOI, bioRxiv/arXiv ID, GitHub/GitLab URLs, or upstream library names (`demestats`, `momi3`, `jthlab`, `penzai`, `diffrax`). |
| Zero local host/user/path/mirror leaks in `tasks/bme-233-*` | **PASS** | Full-tree scan of `tasks/bme-233-bioinformati-faster-inference-of-c/` returned zero matches for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`. Required MIT notice resides privately in `solution/NOTICE` only. |
| `task.toml` compliance | **PASS** | `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `gpus = 0`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]`. |
| Public handoff & pinned integrity | **PASS** | All 9 public file SHA-256 hashes match `PUBLIC-HANDOFF.md`; `tests/pinned_sfs/{__init__.py,operators.py}` are byte-identical to `environment/sfs/{__init__.py,operators.py}`. |

### Gate 2 — Real-BME-Systems Authenticity & Container Hygiene

- **Authentic BME Computation**: Verified. The task executes the finite-sample two-population continuous-migration allele frequency spectrum ODE (`lift_cm`) directly atop upstream sparse drift, directed jackknife-downsampled migration, and mutation operators (`sfs/operators.py`), computing exact transfer responses, truncated branch lengths, and all four first-order demographic / mixed-mutation log-parameter sensitivities, followed by weighted tangent-space rank-$r$ spectrum compression (`pack`) under five ascertainment panels and background-subtracted sensitivity peak locks. This is genuine computational population genetics, not a stdin/stdout JSONL puzzle or black-box ML wrapper.
- **Container & Offline Determinism**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, pins `CUDA_VISIBLE_DEVICES=""` and `OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2`, runs 100% offline deterministically on CPU (`gpus = 0`, no GPU compose file required), and peaks at `190.56 MiB` RSS (`<< 3 GiB` limit).
- **Clean Oracle Solution**: `solution/solve.sh` only copies `solution/migration.py` and `solution/lift.py` into `/workspace/sfs/` and runs `smoke.py`. Zero `/tests/` access or environment manipulation.

### Gate 3 — Anti-Shortcut, Fairness & Discrimination

- **Non-Trivial / Anti-Shortcut**: Joint optimization of orthonormal frames $(U, V)$ for coupled 9-channel minimax $L_\infty$ approximation (5 raw channels + 4 background-subtracted channels $T[c] - M[c]T[0]$) subject to channel-specific weighted projections and gauge orthogonality is a non-convex manifold minimax problem, not a self-fuzzable exact-output or convex KKT shortcut. `CONTRACT.md` specifies exact mathematical definitions and tolerances without leaking solver or optimizer recipes.
- **Fairness & Contract Compliance**: Every requirement, coordinate/clock convention, operator scaling rule, tolerance, metric formula, and threshold (`<= 0.720` per-history max, `<= 0.560` 12-history mean) is explicitly specified in `instruction.md` + `environment/CONTRACT.md`. Direct programmatic inspection of `tests/hidden_ref.npz` confirmed uniform `1980-01-01` ZIP timestamps and 100% adherence of all 12 hidden histories across 6 regimes (`ns`, `rank`, `epochs`, `probes`, non-zero $M[c]$ denominators) to `CONTRACT.md` input bounds.
- **Oracle Headroom**:
  - Binding per-history max SLA (`0.720`): oracle max `0.5429–0.5459` (**24.18%–24.59% headroom**, well above `>= 15%`).
  - Pooled 12-history mean SLA (`0.560`): oracle mean `0.3045–0.3105` (**44.55%–45.63% headroom**).
  - ODE relative error tolerance (`2e-8`): oracle worst `1.65e-9` (**12× margin**).
  - Timeout budget (`600 s`): oracle verify `15.674 s` (**38.3× headroom**); time does not enter any score.
- **Verified Wrong-Control & Strong-Baseline Discrimination (`b-controls/`)**:
  - `1_nop`: `3/49` pass, reward `0.0`.
  - `2_standalone_bypass`: `47/49` pass (fails both `aux` operator provenance tests), reward `0.0`.
  - `3_decoupled_no_bg_minimax`: `33/49` pass (max `21.98`), reward `0.0`.
  - `4_strong_frob_reweight` (competent baseline: exact Magnus-6 ODE + exact calibration + iteratively channel-reweighted 9-channel analytic-gradient L-BFGS Frobenius L2): `33/49` pass — fails 11/12 histories across **all 6 regimes**, all 5 pooled means (`0.779–0.943` vs `0.560`), and all 5 maxes (`0.994–1.223` vs `0.720`), reward `0.0`.
  - `5_weighted_svd_T0`: `33/49` pass (max `15.49`), reward `0.0`.
  - `0_blind_minimax_sanity` (Role B independent prototype): `49/49` pass, reward `1.0`.

---

## 3. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Directly inspected artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle** (`bme-233-bioinformati-faster-inference-of-c-oracle/bme-233-bioinformati-faster-infe__GzQGabt`):
  - `result.json`: `n_errors: 0`, `exception_info: null`, `verifier_result.rewards.reward: 1.0`.
  - `verifier/reward.txt`: `1.0`.
  - `verifier/results.json`: `49/49` passed across all 9 families (`elapsed_sec: 15.674`, `peak_rss_mib: 190.56`).
- **Nop** (`bme-233-bioinformati-faster-inference-of-c-nop/bme-233-bioinformati-faster-infe__Zq8KoRp`):
  - `result.json`: `n_errors: 0`, `exception_info: null`, `verifier_result.rewards.reward: 0.0`.
  - `verifier/reward.txt`: `0.0`.
  - `verifier/results.json`: `3/49` passed, `46/49` failed across all 9 families (`elapsed_sec: 0.224`, `peak_rss_mib: 58.71`).

---

## 4. Ground-Truth Spot-Checks (`tests/grade.py` vs `CONTRACT.md`)

1. **ODE Clock, Log-Sensitivity Signs, Kronecker Order & Absorbing Monomorphic States** (`grade.py:solve_magnus6_from_aux` vs `CONTRACT.md` + `upstream-repo/src/demestats/sfs/{momints.py,migration.py}`):
   - Verified `epochs[::-1]` forward integration from old to young with log-linear interpolation in age (`s = 1 - u_frac`).
   - Verified log-sensitivity signs (`-0.25/N_A`, `-0.25/N_B`, `+m_AB`, `+m_BA`), directed donor/recipient Kronecker layout (`kron(u1[0], u1[1]) + kron(IA, u2[1])` for `A->B`, `kron(v1[1], v1[0]) + kron(v2[1], IB)` for `B->A`), and directly tested `sfs/operators.py` on `(4,4)`, `(5,6)`, `(10,10)` to confirm columns `0` and `-1` of `DA`, `DB`, `MAB`, `MBA` are strictly zero (`< 1e-13`), validating the exact `[1:-1, 1:-1]` reduction and `(0,0)` mutation source term.
2. **Weighted Frobenius Calibration & Gauge Orthogonality** (`grade.py:weighted_projection_Z` & lines 442–466 vs `CONTRACT.md`):
   - Verified that `Z[0] = D[0]^{-1} (Q_u Q_u^T W_0 Q_v Q_v^T) E[0]^{-1}` and `Z[c>0] = D[c]^{-1} (P_L + P_R - P_L P_R)(W_c) E[c]^{-1}` are the exact unique weighted Frobenius projections onto `{U A V^T}` and `{U B^T + G V^T}` respectively, and gauge checks `max|U^T D[c]^2 L[c-1]| <= 1e-8`, `max|V^T E[c]^2 R[c-1]| <= 1e-8` match `CONTRACT.md`.
3. **Background-Subtracted Peak Metric `M[c]` & `peak(c, X, Y)`** (`grade.py:compute_scores` vs `CONTRACT.md`):
   - Verified exact formula correspondence for `M[c]_i = F_ref[0,i] * F_ref[c,i] / (F_ref[0,i]^2 + (0.1 * mean(F_ref[0]))^2)`, `peak(c, X, Y) = d * max|D[c](X-Y)E[c]| / ||D[c] X E[c]||_F`, channel scoring `max(s_raw, s_bg)` for `c > 0`, and non-strict inequality thresholds (`<= 0.720`, `<= 0.560`).

---

## 5. Summary

No defects found. Approved for `ready_for_luna`.
