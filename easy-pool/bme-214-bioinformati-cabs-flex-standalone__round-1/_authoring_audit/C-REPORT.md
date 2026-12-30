# Role C Independent Audit Report — `bme-214-bioinformati-cabs-flex-standalone` (Round 1)

**Verdict:** `ready_for_luna`  
**Audit Score:** **96 / 100**  
**Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding

| Check | Evidence | Status |
| --- | --- | --- |
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2026`, *Bioinformatics* 42(12), `btag876`, DOI `10.1093/bioinformatics/btag876` | PASS |
| `paper.pdf` exists & valid PDF | Symlink to prefetched 8-page PDF (`PDF document, version 1.4`, magic `%PDF-1.4`) | PASS |
| `paper.txt` exists & `>= 14,000` chars | Symlink to prefetched full text: **19,302 bytes** (295 lines), verified full text of *CABS-flex standalone 3* | PASS |
| `PROVENANCE.md` section-to-code map | Maps manuscript §§1–5, Fig 1A/B, Table 1 to exact upstream files & line ranges (`CABS/utils/utils.py:335–386`, `CABS/core/trajectory.py:77–100,258–290,379–392`, `CABS/analysis/cmap.py:20–52,57–58,96–105,116–127`, `CABS/analysis/cluster.py:8–18,114–120`, `CABS/core/job.py:901,2240–2251,2348`) and explicitly documents Round-1 benchmark extensions | PASS |
| `upstream-repo/` exists & exact `head_sha` | `git rev-parse HEAD` = `8c2b291bd8276fee1443a7d172bf0eadab759537` (exact match to `seed_spec.json`) | PASS |
| Substantive source-code integration on critical path | Verified direct extraction of weighted Kabsch SVD (`environment/utils.py`), `Trajectory.superimpose_to` (`environment/trajectory.py`), `ContactMapFactory.mk_dmtx`/`mk_cmtx` (`environment/cmap.py`), and `Clustering.representatives` (`environment/cluster.py`). Enforced at runtime via SHA-256 byte integrity checks, anti-monkey-patching checks, and live call-count tracing (`upstream_execution_trace`: `kabsch=32, superimpose_to=1, mk_dmtx=32, mk_cmtx=32, representatives=1, reduce=1, fractions=1, profiles=1`); `standalone_bypass` scores `0.0` | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance / Environment Leak Audit

- **Full-directory regex scan** across `tasks/bme-214-bioinformati-cabs-flex-standalone/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for:
  - Paper title, authors (`Nithin`, `Wroblewski`/`Wróblewski`, `Szukalo`/`Szukało`, `Fasemire`, `Kuriata`, `Kurcinski`, `Kolinski`/`Koliński`, `Kmiecik`), tool/org names (`CABS-flex`, `cabsflex`, `lcbio`), venue (`Bioinformatics`), DOI/IDs (`10.1093`, `btag876`, `2606.24487`, `arxiv`, `biorxiv`), repository/web URLs (`github.com`, `gitlab.com`, `http://`, `https://`): **0 matches**.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), internal paths (`/data/shared`), domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches**.
- **`task.toml` metadata check**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- No task-root `README.md` or stray authoring metadata present inside `tasks/bme-214-bioinformati-cabs-flex-standalone/`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Biomedical Computation Authenticity**: Executes authentic coarse-grained Cα protein backbone trajectory analysis derived from the upstream CABS-flex codebase: weighted Kabsch rigid-body superposition (`utils.kabsch` / `Trajectory.superimpose_to`), sequence-separated residue contact maps (`j - i >= 4`, strict distance cutoff via `ContactMapFactory`), weighted structural ensemble profiles (mean coordinates `M`, mean Euclidean excursion `A`, displacement covariance `D`), and multi-replica conformer archiving coupled to an irreversible 2-pass serial affinity fractionation protocol (`pipeline.fractions` mass-balance root finding via `brentq`). Not a generic ML wrapper or synthetic stdin/stdout puzzle.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and preserves default `root` user.
  - `gpus = 0` (`needs_gpu = false`); no GPU compose file required.
  - 100% offline, single-threaded BLAS deterministic CPU verification (`max_abs_diff = 0.000e+00` across repeated calls interleaved with unrelated inputs).
  - Peak verifier RSS = **163.78 MiB** (`<= 3072 MiB` limit).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

### Fairness & Non-Leakage
- `CONTRACT.md` specifies the physical model, units (ångströms), indexing (`r * T + t`), contact rule (`j - i >= 4`, strict `<`), replica mass conservation (`1e-9`), 2-pass serial equilibrium equations (`α = 0.35, 0.48`), profile formulas `(M, A, D, H, L)`, independent reconstruction tolerance (`1e-7`), determinism tolerance (`1e-12`), and all 10 quantitative limits cleanly without leaking closed-form or heuristic solver recipes (no mention of implicit differentiation of serial washes, Schur-complement exchange, backward thinning, or projected Gauss-Newton).
- `solution/solve.sh` only appends `profiles.inc` and `reduce.inc` after `# EDIT BELOW` in `/workspace/trajectory.py` and `/workspace/cluster.py`; it never accesses `/tests/` or cheats.

### Ground-Truth Spot-Checks (`tests/verify.py` & `tests/regimes.py` vs `CONTRACT.md`)
1. **Direct `Trajectory.profiles` invariants (`verify.py:424–508`)**: Tests 6 cases (`F ∈ [4, 10]`, nonnegative normalized rows including zero weights and one-hot, stationary residues, rigid translation, rigid rotation, all-stationary). Checks `max_err <= 1e-7`, immutability, zero stdout, symmetry (`<= 1e-9`), PSD (`min_eig >= -1e-8`), Cauchy–Schwarz `A^2 <= diag(D) + 1e-9` (exact by Jensen's inequality), and stationary zeros (`<= 1e-10`). All directly derivable from `CONTRACT.md`; oracle achieves `max_err <= 2.84e-14`.
2. **Exact cutoff boundary (`edge_exact_cutoff_eq`, `verify.py:521–525`, `regimes.py:546–553`)**: Places residues 0 and 4 at exact distance `6.0 Å` on frame 0 with `cutoff = 6.0` and verifies `contacts[0, 0] == 0.0`, matching both `CONTRACT.md` ("Equality gives zero") and upstream `ContactMapFactory.mk_cmtx` (`np.clip(np.sign(-mtx + thr), 0, 1)`). Oracle passes with `rec_err = 1.78e-15`.
3. **Domain bounds, replica inventory & SLA formulas (`verify.py:216–287, 816–864`)**: All 12 edge cases and all 8 scored regimes (`8 × 64 = 512` trajectories) lie strictly inside the documented domain (`8 <= N <= 80, 1 <= R <= 4, 1 <= T <= 100, 6 <= F <= 300, 2 <= S <= 6, max(3, R) <= k <= min(40, F-1)`, affinities in `[1e-6, 1e6]`, all-ones row included). Normalization denominators `V = trace(D)`, `J = sum(H(1-H))`, RMS aggregation, and inclusive ceilings (`{0.0715, 0.0537, 0.0871, 0.1684, 0.0134}` pooled; `{0.0754, 0.0554, 0.0902, 0.1714, 0.0141}` per-regime) match `CONTRACT.md` verbatim.
4. **SHA-256 integrity hashes (`verify.py:29–46`)**: Independently recomputed SHA-256 hashes of `environment/{pipeline,utils,cmap}.py` and the editable prefixes of `environment/{cluster,trajectory}.py` up to `    # EDIT BELOW\n` — exact 5/5 match.

### Anti-Shortcut & Round-1 Discrimination
- Verified Role B's `b-controls/r1-results/*/results.json` directly on disk: all **8 wrong controls fail `0.0`**, including:
  - `nop` (`0.0`, `8/83`)
  - `standalone_bypass` (`0.0`, `20/83`)
  - `r0_parallel_reweight` — archived Round-0 winning strategy (`0.0`, `20/83`)
  - `r0_parallel_with_repmass` — Round-0 strategy upgraded with exact replica mass (`0.0`, `38/83`, pooled contact `0.3250`, activity `0.3764`)
  - `strong_kmedoids_full5qp` (`0.0`, `38/83`)
  - `strong_mhl_quadrature` (`0.0`, `41/83`)
  - `strong_pass1_only` (`0.0`, `38/83`)
  - `strong_linearized_5axis_quadrature` — ultra-strong 5-axis 2-pass Frank-Wolfe + replica-constrained FISTA baseline (`0.0`, `41/83`, fails all 5 pooled axes: `pos=0.1754, exc=0.1004, cov=0.1503, con=0.2343, act=0.0360`).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps verified **after** final modification of `tests/regimes.py` at `19:05:39 +0800`; both runs share identical `task_checksum = d03518b80605bedf57df5b38f4a904010a7ee1473048f4515c8780cbbaabc702`):

| Receipt | Trial ID | `reward.txt` | `exception_info` | `reward_valid` | Cases Passed | Elapsed | Peak RSS |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `oracle` | `bme-214-bioinformati-cabs-flex-s__VUfiAJb` | **1.0** | `null` | `true` | **83 / 83** (`0` fail) | **38.55 s** | **163.78 MiB** |
| `nop` | `bme-214-bioinformati-cabs-flex-s__trGygji` | **0.0** | `null` | `true` | **8 / 83** (`75` fail) | **8.92 s** | **163.31 MiB** |

- **Oracle Headroom**:
  - Pooled: Position `+32.08%`, Excursion `+34.25%`, Covariance `+36.27%`, Contact `+16.48%`, Activity `+41.16%`.
  - Minimum headroom across all **45 / 45** continuous SLAs (5 pooled + 40 per-regime): **`+16.28%`** (`regime_3_catalytic_loop_gating` contact `0.143501 <= 0.1714`), comfortably `>= 15%`.

---

## 6. Final Decision

All hard-reject gates pass with zero defects. Approved as **`ready_for_luna`** with score **96 / 100**.
