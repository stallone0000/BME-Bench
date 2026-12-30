# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 2)

- **Task ID**: `bme-233-bioinformati-faster-inference-of-c`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only offline demographic SFS ODE + tangent-space cache)
- **Verdict**: `ready_for_luna`
- **Audit Score**: `97 / 100`
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding Audit (PASS)

- **Seed Metadata (`seed_spec.json`)**:
  - Publication year: `2026` (`Bioinformatics`, DOI `10.1093/bioinformatics/btag511`).
  - Official repo: `https://github.com/jthlab/demestats`, expected `head_sha = 37b9b9e76196875deb391095cf8b1e0c1320a28f`.
- **On-Disk Paper Artifacts**:
  - `authoring/bme-233-bioinformati-faster-inference-of-c/paper.txt`: **78,136 bytes** (`>= 14,000` chars).
  - `authoring/bme-233-bioinformati-faster-inference-of-c/paper.pdf`: valid PDF (`%PDF-1.5`, symlinked to prefetched copy).
- **Upstream Repo & Source-Code Integration**:
  - `authoring/bme-233-bioinformati-faster-inference-of-c/upstream-repo/` exists with verified `git rev-parse HEAD == 37b9b9e76196875deb391095cf8b1e0c1320a28f`.
  - `PROVENANCE.md` maps specific paper sections/equations (§2 Eq (1), §2.2.1 Eq (2), §2.2.2 Eq (3) & Proposition 1, §2.2.3 Proposition 2 Eq (4), §§3.1–3.2) to upstream files (`src/demestats/sfs/momints.py`, `src/demestats/sfs/migration.py`, `sfs/events/lift.py`, `sfs/events/admix.py`, `sfs/events/split1.py`, `loglik/sfs_loglik.py`) and records verified SHA-256 digests (`momints.py`: `a4ee6610...`, `migration.py`: `e47e126d...`).
  - `environment/sfs/operators.py` directly embeds the seven upstream finite-sample sparse SFS moment-closure operators (`_downsample`, `_drift`, `_migration`, `_mutation`, `_ibis`, `_jackknife0`, `_jackknife`, `lift_cm_aux`) on the critical execution path.
  - Anti-bypass verified: `c2_standalone_bypass` fails `0/4` on `F2_anti_bypass_scaled_operators` (`reward = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-Visible & Verifier Content Scan**: Case-insensitive regex audit across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed **zero leaks** of paper title, author surnames (`Dilber`, `Terhorst`, `Liang`, `Tan`), journal/venue (`Bioinformatics`), DOI (`btag511`, `10.*`), bioRxiv/arXiv IDs (`586844`), repo/package names (`demestats`, `momi3`, `jthlab`, `penzai`, `diffrax`), or GitHub/GitLab URLs.
- **Host / Environment Hygiene Scan**: Regex scan across the entire `tasks/bme-233-bioinformati-faster-inference-of-c/` tree confirmed **zero leaks** of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua`, `hf-mirror`).
- **Task Configuration & Licensing**:
  - `task.toml` sets `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and contains no `[verifier.environment]`.
  - All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
  - Required MIT license notice is preserved in private `solution/NOTICE` outside the Docker build context.

---

## 3. Real-BME-Systems Authenticity & Container Execution Audit (PASS)

- **Domain Authenticity**: Genuine computational population genetics / bioinformatics computation grounded in the finite-sample two-population allele frequency spectrum (SFS) moment-closure ODE with time-varying log-linear diploid effective population sizes and directed migration rates, coupled with first-order log-parameter sensitivities, exact survival and ancestral split standing-variation conservation, weighted tangent-space gauge/calibration, 6-occurrence admixture pulse replay, and cross-occurrence mixed partials `∂²/(∂u∂v)` of both inherited transmission and normalized mutation spectra.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, disables GPU (`CUDA_VISIBLE_DEVICES=""`), and caps OpenMP/BLAS/PyTorch threads to 2.
  - `tests/` follows native Harbor 0.28.0 main-container layout (`tests/test.sh` and `tests/grade.py` only, both executable, no `tests/Dockerfile`).
  - Peak RSS on oracle is `282.7 MiB` (`<= 3 GiB`), runtime is `59.596 s` (`10.1×` below `600 s` timeout), and repeat-call determinism is exact (`max_abs_diff = 0.0`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **Non-Triviality & Anti-Recipe**: Requires solving a coupled non-convex constrained manifold optimization over tangent-space frames `(U, V)` (spanning 6 fixed survival/split directions with `r - 6` free directions) evaluated through 6 pulse-coupled intervals and differentiated normalized mutation ratios. `CONTRACT.md` specifies mathematical definitions, invariants, and thresholds clearly without leaking optimization algorithms or closed-form recipes.
- **100% Fairness & Headroom**:
  - Every hard invariant, unit/coordinate convention, error metric, tolerance, and threshold in `tests/grade.py` is explicitly defined in `instruction.md` + `environment/CONTRACT.md`.
  - Programmatic AST verification confirmed all 12 hidden replay histories (and all boundary/direct cases) strictly obey `CONTRACT.md` input ranges (`ns in [4,10]`, `1–5` epochs, `dt in [50,1100]`, `sum(dt) <= 3000`, `N in [800,20000]`, `m in [1e-6,6e-4]`, `8 <= r <= min(18, floor(0.36 d))`).
  - Oracle pooled headroom is `18.38%–18.99%` across all 5 binding axes (`>= 15%`), and per-history headroom is `19.7%–31.6%` across all 12 histories. No flaky host-load timing metrics exist.
- **Wrong-Control & Previous-Round Discrimination (Verified from `b-controls/r2/logs_final/`)**:
  - `10/10` wrong controls scored `reward = 0.0`:
    - `c1_nop` (`2/60`), `c2_standalone_bypass` (`44/65`, `F2=0/4`), `c3_no_conservation` (`31/65`, `F5=0/18`).
    - Strong competent baselines all fail `0/12` across all 4 hidden regimes: `c4_strong_single_interval` (`48/65`), `c5_strong_myopic2` (`48/65`), `c6_strong_inherited_only` (`49/65`), `c9_first_order_decoupled` (`51/65`), `c10_role_a_strong_baseline` (`48/65`).
    - Archived prior-round winners both fail `0.0`: `c7_r1_winner_archived` (`31/65`, `F5=0/18`, `F6=0/12`), `c8_r0_winner_archived` (`30/65`, `F5=0/18`, `F6=0/12`).
- **Oracle Integrity**: `solution/solve.sh` only copies `migration.py` and `lift.py` into `/workspace/sfs/` and runs `smoke.py`; no `/tests/` access, hardcoding of hidden histories, or cheating.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)

### Native Harbor 0.28.0 Receipts
- **Oracle** (`synth/b-verify-jobs/bme-233-bioinformati-faster-inference-of-c-oracle/bme-233-bioinformati-faster-infe__kxYjoD5/`):
  - `verifier/reward.txt == 1.0`, `verifier/results.json`: `65/65` checks passed across all 7 families (`F1=4/4, F2=4/4, F3=4/4, F4=18/18, F5=18/18, F6=12/12, F7=5/5`).
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: 38e1fb1a8cc8e35718c7d46bbfe063eaa9c38881406ea2b3ff094bc34df37a20`, completed `2026-12-30T13:58:05Z` (after all task file edits).
- **Nop** (`synth/b-verify-jobs/bme-233-bioinformati-faster-inference-of-c-nop/bme-233-bioinformati-faster-infe__Risd5na/`):
  - `verifier/reward.txt == 0.0`, `verifier/results.json`: `2/60` passed, `58` failed.
  - `result.json`: `exception_info: null`, `reward_valid: true`, identical `task_checksum`, completed `2026-12-30T13:58:42Z`.

### Independent Ground-Truth Spot-Checks (`tests/grade.py` vs `CONTRACT.md`)
1. **ODE Orientation, Clock & Complex-Step Sensitivities**: Verified reverse iteration over youngest-first `epochs`, forward-time log-linear interpolation `p_o * exp((t/dt)*log(p_y/p_o))`, `1/(4N)` drift scaling, donor/recipient Kronecker ordering for both `A->B` and `B->A`, zero-mutation `(0,0)` absorption for `b_mut`, and complex-step log-parameter perturbation `exp(i h)` matching `CONTRACT.md` exactly.
2. **Weighted Calibration & Conservation Algebra**: Verified `Zw = Qu (Qu^T Tw Qv) Qv^T` (`c=0`) and `Zw = Pu Tw + Tw Pv - Pu Tw Pv` (`c>0`) compute the exact unique weighted Frobenius projections onto `{U A V^T}` and `{U B^T + G V^T}` measured against candidate `T_cand`; verified survival column sums and Vandermonde-normalized split standing variation `w[i,j]` match `CONTRACT.md` identically.
3. **Admixture Pulse Convolution, Mixed Cross-Occurrence Partials & Normalized Ratio Differentiation**: Verified binomial convolution `Binom(k, 1-p+px) * Binom(m-k, px)` with monomorphic discarding, alternating odd/even `(u,c)` and `(v,k)` propagation across 6 occurrences, exact quotient-rule mixed partial `P_uv = (B_uv - s_uv P_0 - s_u P_v - s_v P_u) / s_0`, omission of `v, uv` at `n=1`, and all 4 per-regime + pooled ceiling rows.

---

## Final Decision

All mandatory audit gates pass with zero defects (`score = 97`). Approved as **`ready_for_luna`**.
