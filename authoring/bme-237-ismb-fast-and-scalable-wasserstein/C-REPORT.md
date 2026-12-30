# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-237-ismb-fast-and-scalable-wasserstein` (Round 1)

**Verdict:** `ready_for_luna`  
**Score:** `96 / 100`  
**Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

- **Seed & Paper Grounding (`PASS`)**:
  - `seed_spec.json` confirms `pub_year = 2025` (ISMB 2025; arXiv:2411.00614v2, 21 April 2025; *Fast and scalable Wasserstein-1 neural optimal transport solver for single-cell perturbation prediction*).
  - `authoring/bme-237-ismb-fast-and-scalable-wasserstein/paper.pdf` exists on disk as a valid 10-page PDF (1,317,172 bytes via `pdfinfo`).
  - `authoring/bme-237-ismb-fast-and-scalable-wasserstein/paper.txt` exists on disk with `58,251` bytes (`>= 14,000` chars required) and matches the paper title, authors, and arXiv ID.
  - `PROVENANCE.md` accurately maps Paper Sections/Equations (Eqs. 1–16, Figs. 1–4, Materials & Methods, Discussion) to exact upstream repo file paths and line ranges (spot-verified `w1ot/ot.py` lines 136, 227, 375, 560; `w1ot/layers.py` `GroupSort`, `CayleyLayer`, `cayley`; `w1ot/models.py` `LBNN`), and transparently distinguishes benchmark extensions (Round 1 online pulse–wash–rechallenge kinetics, carry, bleed, destructive aliquots) from paper claims.
- **Official Upstream Repo Integration (`PASS`)**:
  - `authoring/.../upstream-repo/` exists with exact `HEAD = 4598d6c51636d1e1a9d04dab0aff2006ceac44ac` matching `seed_spec.json` and `PROVENANCE.md` (`https://github.com/poseidonchan/w1ot`).
  - Substantive upstream code (`GroupSort`, `CayleyLayer`, rectangular `cayley`, `LBNN`, and `Geometry.field`/`Geometry.transport` autograd ray transport) is embedded in `environment/panel/{layers.py,models.py,geometry.py}` on the critical execution path.
  - `tests/pristine/hashes.json` matches all 5 immutable files (`run.py`, `panel/__init__.py`, `panel/geometry.py`, `panel/layers.py`, `panel/models.py`) in `environment/` and `tests/pristine/` byte-for-byte; `PUBLIC-HANDOFF.md` matches all 12 public file SHA-256 digests.
  - Role B verified `standalone_bypass = 0.0` (1/65 pass; rejected at inheritance, anti-bypass `LBNN` sensitivity, and runner `issubclass` checks).

---

## 2. Day-1 Anonymity & Zero Provenance / Environment Leak Check

- **Agent-visible provenance scan (`PASS`)**: Recursive case-insensitive scan of `instruction.md`, `task.toml`, and `environment/**` (including `environment/LICENSE`) confirmed **zero** occurrences of paper title, authors (`Yanshuo Chen`, `Zhengmian Hu`, `Wei Chen`, `Heng Huang`), venue (`ISMB`), `w1ot`, `poseidonchan`, DOI, arXiv/bioRxiv ID (`2411.00614`), or GitHub/GitLab URLs.
- **Local/host/mirror leak scan (`PASS`)**: Recursive scan of the entire `tasks/bme-237-ismb-fast-and-scalable-wasserstein/` tree confirmed **zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **Task metadata (`PASS`)**: `task.toml` specifies `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `verifier.timeout_sec = 720.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and contains **no** `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Computational/Systems Biology Execution (`PASS`)**:
  - The task executes authentic 1-Lipschitz neural optimal transport geometry (`LBNN(48, [48], groups=24)` with `CayleyLayer` orthonormal transforms and `GroupSort(24)` activations, float64 autograd gradient directions `v = -grad phi(x)`) coupled with online causal single-cell perturbation ODE kinetics (Hill drive `F = 1/(1+(C/D)^h)`, relaxation lag `tau`, irreversible substrate conversion `s = 3(1-exp(-kI))`), pooled dose mixtures, unpaired 1D Gaussian-blurred binned detectors, acquisition carryover residue, and pairwise barcode bleed over 24 plates × 5 pulse–wash–rechallenge intervals.
  - Not a stdin/stdout JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Resource Hygiene (`PASS`)**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and executes 100% offline deterministically on CPU.
  - Peak runner RSS for oracle is `749.37 MiB` (well within the `3072 MiB` / `<= 3 GiB` limit). `tests/test.sh` and `solution/solve.sh` are executable (`+x`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-Shortcut & No Recipe Leak (`PASS`)**:
  - Non-convex, partially observed inverse problem (odd doses unobserved, early reads `fraction < 1` requiring causal forward ODE extrapolation to `u = dt`, paired barcode mixing, and inter-epoch acquisition carryover). Not self-fuzzable and not self-certifiable.
  - `environment/CONTRACT.md` specifies exact physical laws, wire protocol, hard constraints, metrics, and ceilings cleanly without prescribing or leaking the solver algorithm (no mention of coupled 2-gate Fisher information, Gauss-Newton/LM MAP estimation, precision priors, or isotonic projection).
- **100% Fairness & Oracle Headroom (`PASS`)**:
  - AST verification confirmed all **54/54 ceilings** (8 operating regimes × 6 metrics + Pool × 6 metrics) in `tests/generator.py` match `environment/CONTRACT.md` verbatim.
  - Oracle achieves `65/65` pass with minimum headroom **`+15.74%`** (`Broad blur / Mean`: `0.006682 <= 0.00793`), meeting the `>= 15%` headroom requirement across every continuous metric. No flaky host-load microbenchmarks.
- **Oracle Cleanliness (`PASS`)**:
  - `solution/solve.sh` only copies `solution/fit.py` to `/workspace/panel/ot.py`. `solution/fit.py` (187 lines) is a clean, deterministic NumPy/SciPy/Numba MAP Gauss-Newton + isotonic-projection solver inheriting `Geometry`, with zero `/tests/` access, zero hardcoded plate seeds, and zero external I/O.
- **Discrimination Controls (`PASS`, all 5 controls verified in `b-controls/r1/`)**:
  - `nop`: `reward = 0.0` (`10/65`, fails 10/12 families; pool ratios `3.16x–106.48x`).
  - `standalone_bypass`: `reward = 0.0` (`1/65`, fails 12/12 families).
  - `decoupled_static`: `reward = 0.0` (`11/65`, fails 9/12 families; pool ratios `2.94x–8.36x`).
  - `strong_competent_baseline` (clean 2-step classical solver with exact 2×2 de-bleed, sequential de-carry, 3-mode cosine smooth rank + ODE L-BFGS on both detectors, strict physical projection): `reward = 0.0` (`11/65`, passes all 11 integrity/safety/budget checks, fails all 54/54 SLAs across all 8 regimes + Pool; pool ratios `1.46x–1.78x`).
  - `r0_winner` (archived Round 0 winning solver from `HARBOR-SOL62M-R0.json`): `reward = 0.0` (`7/65`, fails 11/12 families; pool ratios `4.23x–9.61x` plus constraint violations).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)

Both Harbor 0.28.0 runs executed **after** the final edits to `environment/CONTRACT.md`, `solution/fit.py`, `tests/generator.py`, `tests/grader.py`, and `tests/test.sh`:

| Run | Trial Directory | `reward.txt` | `exception_info` | `results.json` Pass | Stream Wall | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| `oracle` | `synth/b-verify-jobs/bme-237-ismb-fast-and-scalable-wasserstein-oracle/bme-237-ismb-fast-and-scalable-w__X8rUqJv` | `1.0` | `null` | `65 / 65` (12/12 families) | `68.04 s` | `749.37 MiB` |
| `nop` | `synth/b-verify-jobs/bme-237-ismb-fast-and-scalable-wasserstein-nop/bme-237-ismb-fast-and-scalable-w__PnVFbe9` | `0.0` | `null` | `10 / 65` (2/12 families) | `10.43 s` | `599.84 MiB` |

Oracle non-SLA diagnostics from Harbor `verifier/results.json`:
- `upstream_file_integrity = True`, `geometry_inheritance_and_attributes = True`
- `anti_bypass_lbnn_sensitivity = True` (`field_rms = 0.4767`, `lbnn_sensitivity_rms = 0.25839`)
- `determinism_and_no_cross_plate_leak = True` (`max_abs_diff = 0.000e+00`)
- `bounds_and_nonnegative_markers`: `bound_viol = 0.0`, `marker_viol = 0.0`; `dose_monotonicity`: `0.0`; `time_monotonicity`: `0.0`; `rank_order_preservation`: `max_viol = 6.661e-15 <= 1e-8`

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **`Mean` metric & `Detector` Hellinger metric (`tests/grader.py:313-326`, `tests/generator.py:42-77`)**:
   - `Mean` computes `mean_dy = einsum("gdn,gnm->gdm", e, v) / N`, then `sqrt(mean_d(sum_m mean_dy^2))` with no division by 48, matching `CONTRACT.md` exactly since `y_pred - y_true = (s_pred - s_true) * v`.
   - `Detector` computes `sqrt(0.5 * mean_{w,p}(sum_b (sqrt(Pp) - sqrt(Pt))^2))` using fresh endpoint `P_t` over even tracks `0::2` before carry/bleed with equal histogram weights, matching `CONTRACT.md` verbatim.
2. **Causal carryover, pairwise barcode bleed, and rank tie-breaking (`tests/generator.py:308-329`, `tests/grader.py:264,298-305`)**:
   - `H_prev` stores only the immediately preceding fresh read `H_{t-1}` (`L_t = (1-carry)*H_t + carry*H_prev`, `H_prev = H_t`), and partner pairing maps `2m <-> 2m+1` (`Q_t[g] = (1-bleed[g])*L_t[g] + bleed[g]*L_t[b]`), matching `CONTRACT.md`.
   - Untreated rank ordering uses `np.lexsort((np.arange(N), q[g]))` (ascending `q`, ties broken by smaller input index), and `rank_order_preservation` directly evaluates `-geom.phi(y)` through the real `LBNN` network rather than assuming linearity.
3. **`anti_bypass_lbnn_sensitivity` probe (`tests/grader.py:242-251`)**:
   - Perturbs `layers.1.bias` by `-0.35`, shifting `q = -phi(x)` by `+0.35` while keeping `v`, `x`, activation regions, and nonnegativity invariants intact, cleanly verifying genuine dependence on the `LBNN` potential (`lbnn_sensitivity_rms > 1e-3`).

---

## 7. Final Approval

All mandatory gates (full-text 2025 paper + official repo grounding, Day-1 anonymity, real-BME-systems authenticity, fairness and `>= 15%` oracle headroom, non-trivial baseline + Round 0 winner discrimination, and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts) pass with **0 defects**. Approved as **`ready_for_luna`** (`score = 96`).
