# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-214-bioinformati-cabs-flex-standalone` (Round 2)

**Verdict**: `ready_for_luna`  
**Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Upstream Repo Verification
| Check | Status | Evidence |
| --- | :---: | --- |
| Publication year in `(2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026`, *Bioinformatics* 42(12) `btag876`, DOI `10.1093/bioinformatics/btag876`. |
| `paper.pdf` exists & valid PDF | PASS | `authoring/.../paper.pdf` resolves to valid `PDF document, version 1.4, 8 page(s)` (`912,846` bytes). |
| `paper.txt` exists (`>= 14,000` chars) | PASS | `authoring/.../paper.txt`: `19,302` bytes (`295` lines). |
| `PROVENANCE.md` maps Paper Sections -> Upstream Files | PASS | Maps §§1–5, Fig 1A/B, Table 1 to `CABS/utils/utils.py:335-386`, `CABS/core/trajectory.py:77-100,258-290,379-392`, `CABS/analysis/cmap.py:20-52,57-58,96-105,116-127`, `CABS/analysis/cluster.py:8-18,114-120`, and `CABS/core/job.py:901,1382-1390,2240-2251,2348`, while transparently distinguishing upstream extractions from Round 1/2 benchmark extensions. |
| `upstream-repo/` exists at exact `head_sha` | PASS | `git -C upstream-repo rev-parse HEAD` == `8c2b291bd8276fee1443a7d172bf0eadab759537` (exact match to `seed_spec.json`). |
| Substantive source-code integration on critical path | PASS | Verified direct lineage of `environment/utils.py` (`ranges`, weighted `kabsch`), `environment/trajectory.py` (`Trajectory.superimpose_to`), `environment/cmap.py` (`ContactMapFactory.mk_dmtx`, `mk_cmtx`), and `environment/cluster.py` (`Clustering.representatives`) against `upstream-repo/CABS/...`. Role B's `F1` byte-integrity SHA-256 locks and `F2` live call-trace wrappers enforce execution through all upstream stages (`c2_standalone_bypass == 0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- **Agent-visible & full task directory regex audit** (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0** paper title, author (`Nithin`, `Wroblewski`, `Szukalo`, `Fasemire`, `Kuriata`, `Kurcinski`, `Kolinski`, `Kmiecik`), venue, DOI (`10.1093`), arXiv/bioRxiv ID (`2606.24487`), GitHub/GitLab URL, or upstream repository/tool name (`cabs`, `lcbio`) leaks.
  - **0** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Public handoff integrity**: All 10 public file SHA-256 hashes match `PUBLIC-HANDOFF.md` exactly.

---

## 3. Real-BME-Systems Authenticity & Container Audit
- **Authentic biomedical computation**: Executes genuine coarse-grained Cα protein backbone trajectory analysis on 3D ensembles with randomized proper `SO(3)` rigid motions per frame: weighted Kabsch rigid superposition (`superimpose_to` -> `kabsch`), pairwise Euclidean distance and strict nonlocal contact maps (`mk_dmtx` -> `mk_cmtx`, `j - i >= 4`), replica-mass-conserving representative conformer archiving (`Clustering.representatives` -> `reduce`), nonlinear two-pass irreversible contact-protected pulse labeling + dual-channel competitive capture (`brentq` log-activity balance with `3 sqrt(b)` tagged affinity) + contact-Hamming reversible Markov relaxation (`pipeline.fractions`), and weighted excursion/covariance structural profiles (`Trajectory.profiles`). Not an offline stdin/stdout JSONL puzzle or a generic ML `model.fit()` wrapper.
- **Container & resource profile**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` image with default `root` user and `PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline and deterministically on CPU (`gpus = 0`, verifier pins `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`).
  - Peak verifier RSS in Harbor oracle run: `128.33 MiB` (`<= 3072 MiB` / 3 GiB limit, `23.9x` headroom); runtime `35.46s` (`16.9x` below `600s` timeout).
  - No leftover task Docker containers.

---

## 4. Anti-Shortcut, Fairness & Oracle Integrity Audit
- **No recipe leak & non-trivial optimization**: `CONTRACT.md` defines the exact physical model, interfaces, invariants, and thresholds without leaking solver recipes (e.g., simplex-tangent analytical Jacobians, Schur-complement rank-1 exchange, or projected Gauss-Newton refinement). The problem couples discrete subset selection (`k` observed conformers under per-replica mass conservation) with nonlinear two-pass pulse-capture-relaxation dynamics, preventing trivial self-fuzzing or closed-form KKT shortcuts.
- **100% fairness**: Every tested contract invariant, tolerance, metric formula, regime/pooled aggregation rule, and passing limit in `tests/run_verifier.py` and `tests/reference_physics.py` matches `instruction.md` + `environment/CONTRACT.md` verbatim.
- **Oracle solution integrity (`solution/`)**: `solve.sh` patches only below `# EDIT BELOW` in `trajectory.py` and `cluster.py`. `profiles.inc` (8 lines) computes exact weighted `(M, A, D)`. `reduce.inc` (198 lines) performs analytical tangent-space Jacobian construction, backward Schur-complement thinning, rank-1 replica-preserving exchange with 18 deterministic restarts, and projected Gauss-Newton refinement. Zero `/tests/` reads or cheating.
- **Discrimination controls verified (`b-controls/r2_controls.py` & `b-controls/r2-results/*.json`)**:
  - `c1_nop`: `0.0` (`9/54` pass)
  - `c2_standalone_bypass`: `0.0` (`15/54` pass, fails `F2` + `F4–F9`)
  - `c3_decoupled_static`: `0.0` (`29/54` pass, fails all 25 quantitative checks across all 4 regimes + pooled)
  - `c4_strong_competent_baseline` (bug-free 2-step solver: assay-weighted joint PCA+contact+log-bias PAM medoids + exact analytical adjoint L-BFGS-B optimization of `u` through full 2-pass pulse-capture-relaxation + exact `profiles`): `0.0` (`29/54` pass, fails **every** quantitative axis in **every** regime: pooled Pos `0.0975`, Exc `0.0789`, Cov `0.1002`, Con `0.1751`, Pro `0.004233`)
  - `c5_r1_winning_strategy` (Round-1 winning strategy carryover optimizing untreated contact-free `fractions(weights, bias, contacts=None)` via analytical L-BFGS-B): `0.0` (`29/54` pass, fails all 25 quantitative checks across all 4 regimes + pooled: pooled Pos `0.1312`, Exc `0.0782`, Cov `0.1145`, Con `0.2019`, Pro `0.029739`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
Inspected Role B's native Harbor 0.28.0 artifacts directly on disk (timestamps `2026-12-30 20:05:08` and `20:06:05 +0800`, strictly after latest task/test modification at `20:04:44 +0800`):

- **Oracle (`bme-214-bioinformati-cabs-flex-standalone-oracle/bme-214-bioinformati-cabs-flex-s__2fP6QyD`)**:
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info: null`, `rewards: {"reward": 1.0}`
  - `verifier/results.json`: `54/54` passed (`0` failed), `elapsed_sec: 35.457`, `peak_rss_mib: 128.33`
  - Pooled oracle scores & fair headroom (all `>= 15%`):
    - Position: `0.042445 <= 0.0533` (**20.37%**)
    - Excursion: `0.025496 <= 0.0400` (**36.26%**)
    - Covariance: `0.037318 <= 0.0666` (**43.97%**)
    - Contact: `0.098948 <= 0.1339` (**26.10%**)
    - Process: `0.000553 <= 0.001112` (**50.25%**)
  - Minimum per-regime headroom across all 20 regime-axis checks: **19.26%** (Regime 2 Contact: `0.110535 <= 0.1369`) and **19.88%** (Regime 3 Position: `0.043143 <= 0.05385`).
- **Nop (`bme-214-bioinformati-cabs-flex-standalone-nop/bme-214-bioinformati-cabs-flex-s__LWUaDU9`)**:
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info: null`, `rewards: {"reward": 0.0}`
  - `verifier/results.json`: `9/54` passed (`45` failed), `elapsed_sec: 13.004`, `peak_rss_mib: 115.3`

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md` & `environment/`)
1. **Two-pass pulse, competitive capture & Markov relaxation (`reference_physics.py:ref_fractions` vs `pipeline.py:fractions` vs `CONTRACT.md`)**: Verified algebraic equivalence of `N = (7 + sqrt(1 + 8P))/2`, binary Hamming distance `c[f] + c[g] - 2(C @ C^T)`, pass constants `(0.35, 0.45)` and `(0.48, 0.90)`, pulse rate `0.8 exp(-c/N) v/(1+v)`, dual-channel capture `E = [b, 3 sqrt(b)]` with `[-40, 40]` `brentq` bracket (strictly valid over `[1e-6, 1e6]`), and reversible Markov transition `d * (1 - out_rate) + d @ jump` (diagonal `tau K[f,f] p[f]` cancels identically with off-diagonal formulation).
2. **Live execution trace fairness (`run_verifier.py:check_live_execution_and_immutability` vs `CONTRACT.md`)**: Verified that the wrapper asserts exact call counts/ordering for `superimpose_to (1x)`, `kabsch (Fx)`, `mk_dmtx (Fx)`, `mk_cmtx (Fx)`, `representatives (1x)`, `reduce (1x)` and trailing `["fractions", "profiles"]`, while fairly allowing valid solvers to invoke `fractions` or `profiles` internally inside `reduce()`.
3. **Contact cutoff equality & quantitative SLA limits (`reference_physics.py` & `workloads.py` vs `CONTRACT.md`)**: Confirmed strict `< cutoff` contact semantics (equality yields `0.0` in both `cmap.py:mk_cmtx` via `clip(sign(-mtx+thr), 0, 1)` and `ref_contacts`), exact match of all 5 pooled and 5 per-regime limits, and exact match of all direct-profile tolerances (`1e-7`, `-1e-12`, `1e-9`, `-1e-8`, `1e-10`) and archive tolerances (`1e-9` sum/replica mass, `1e-7` reconstruction, `1e-12` determinism).

---

## Final Decision
Zero defects found across provenance, anonymity, real-BME-systems authenticity, fairness, discrimination, and Harbor 0.28.0 receipts. **Approved: `ready_for_luna` (`score = 96`)**.
