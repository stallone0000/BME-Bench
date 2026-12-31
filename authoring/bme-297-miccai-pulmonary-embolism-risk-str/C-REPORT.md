# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-297-miccai-pulmonary-embolism-risk-str`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only)
- **Audit Decision**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Defects Found**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification
- **Publication Year & Source**: `seed_spec.json` confirms `pub_year = 2026` (MICCAI 2026, DOI `10.1007/978-3-032-38172-9_47`, arXiv `2606.25956v2`, official repo `https://github.com/creatis-myriad/genesis`).
- **Full-Text Artifacts**:
  - `authoring/bme-297-miccai-pulmonary-embolism-risk-str/paper.pdf`: verified valid PDF 1.7, 11 pages.
  - `authoring/bme-297-miccai-pulmonary-embolism-risk-str/paper.txt`: verified 30,022 chars (812 lines), exceeding the 14,000-char minimum.
- **Provenance Mechanism Map**: `PROVENANCE.md` maps paper sections/figures/tables (§2.1, Fig. 1, §2.2 Fig. 2c, §3.1, §3.2 Table 4, §§1, 3.1–4, Tables 1–3) to exact upstream repo paths (`src/genesis/data/utils/networkx.py`, `models/gnn/vn_g.py`, `analysis/scores/qanadli.py`, `analysis/scores/mastora.py`, `analysis/config.py`).
- **Upstream Repo & Source Integration**:
  - `upstream-repo/` exists on disk with verified `git rev-parse HEAD == 5fc459882db377f4f62f8df8503c7146e2040fc9`, matching `seed_spec.json` and `PROVENANCE.md`.
  - Direct cross-check confirms substantive upstream code integrated on the critical execution path:
    - `environment/vn_g.py`: integrates `networkx_line_graph` and `Fusion.forward` (adapted from `VN_Gv2_MessagePassing.forward` for dense single-tree patient-pool + edge-transit fusion).
    - `environment/scores.py`: integrates `ArteryLevel`, `networkx_find_root`, `qanadli`, `mastora`, and `DEGREE_THRESHOLDS`.
    - `environment/pipeline.py`: invokes `vn_g.networkx_line_graph`, `vn_g.Fusion`, `vn_g.register`, `scores.recover`, `scores.qanadli`, and `scores.mastora`.
    - Byte-integrity and pre/post runtime bytecode anti-monkey-patch checks in `tests/ref_checks.py` match the exact `environment/` SHA-256 digests (`pipeline.py`: `fd1498c0...`, `vn_g.py` prefix 3886 B: `2f4ffdfe...`, `scores.py` prefix 10385 B: `f63b1fed...`), and Role B's `ctrl2_bypass` confirms bypass attempts fail with `0.0`.

---

## 2. Day-1 Anonymity & Hygiene Audit
- **Agent-Visible Provenance Sweep** (`instruction.md`, `environment/**`, `task.toml`): **PASS** — zero paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, or GitHub/GitLab URLs. `environment/LICENSE` contains Apache 2.0 terms without author attribution leaks.
- **Host/Environment Hygiene Sweep** (`tasks/bme-297-miccai-pulmonary-embolism-risk-str/**`): **PASS** — zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs.
- **`task.toml` Compliance**: **PASS** — `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `network_mode = "no-network"`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene
- **Authenticity**: **PASS** — authentic coupled paired-CTPA pulmonary vascular-graph inverse problem combining 6-block rigid axial motion registration (`vn_g.register`) and two-pass pre-blur transverse clot occupancy deconvolution (`scores.recover`) under bolus enhancement drift, pass-specific transient contrast mixing, axial Gaussian PSF blur, boundary/calibration noise, streaks, and missingness, feeding directly into upstream arterial line-graph virtual-node fusion and clinical Qanadli/Mastora/volume computation. Neither an offline JSONL puzzle nor a generic black-box ML wrapper.
- **Container & Offline Determinism**: **PASS** — `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2` and `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically within `551.02 MiB` peak RSS (limit `3072 MiB`) and `77.1 s` wall time (limit `600 s`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit
- **No Algorithm Leakage / Not Self-Fuzzable**: `environment/CONTRACT.md` specifies geometry, forward observation assumptions, scoring equations, and acceptance ceilings without revealing inverse algorithm recipes. The coupled non-convex discrete registration + blind-baseline/transient-artifact deconvolution + discontinuous Qanadli/Mastora tree scoring is non-trivial and not self-certifiable via KKT conditions.
- **Oracle Integrity**: Inspected `solution/solve.sh`, `solution/vn_g.inc`, and `solution/scores.inc`. Pure physics/signal-processing implementation (correlated-boundary Mahalanobis wall energy + robust HU concordance + marginal median registration; IRLS baseline/drift + PSF-equalized mixing suppression + trapezoidal matched-filter dictionary + robust nonlinear amplitude refit + soft model averaging). Zero `/tests/` access, zero hardcoded seeds, zero cheating.
- **Oracle Headroom**: Verified directly from Harbor oracle `verifier/results.json` across all 78 continuous SLA checks (`12 × 6` per-regime + `6` pooled):
  - Minimum per-regime headroom: **`+21.51%`** (`G07_I`: `0.02496 <= 0.0318`).
  - Binding pooled headroom: **`+22.64%`** (`pooled_I`: `0.01965 <= 0.0254`).
  - All 78 checks exceed the `>= 15%` fairness threshold; zero flaky host-load microbenchmarks.
- **Wrong-Control & Strong-Baseline Discrimination** (verified against `authoring/.../b-controls/result_*.json` and baseline source code):
  - `ctrl1_nop`: `0.0` (`3/6`, AST unchanged-stub rejection).
  - `ctrl2_bypass` (monkey-patching): `0.0` (`6/87`, caught by `anti_monkey_patch_pre`).
  - `ctrl3_decoupled_naive`: `0.0` (`32/97`, fails `13/13` scoring families).
  - `ctrl4_strong_competent` (bug-free 6-block Huber registration + IRLS drift + NNLS deconvolution): `0.0` (`57/97`, fails `13/13` scoring families).
  - `ctrl5_strong_tv_deconv` (near-exact registration `D=0.011` + PSF-equalized mixing + FISTA convex TV+L1 deconvolution): `0.0` (`56/97`, fails `13/13` scoring families).

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks
- **Harbor `oracle` Receipt** (`synth/b-verify-jobs/bme-297-miccai-pulmonary-embolism-risk-str-oracle/bme-297-miccai-pulmonary-embolis__YQgch5g`):
  - `verifier/reward.txt == 1.0`, `result.json` `exception_info == null`, `n_errors == 0`.
  - `verifier/results.json`: `97/97` checks passed across all 17 families (`5,376` unseen trees evaluated), elapsed `77.098 s`, peak RSS `551.02 MiB`.
- **Harbor `nop` Receipt** (`synth/b-verify-jobs/bme-297-miccai-pulmonary-embolism-risk-str-nop/bme-297-miccai-pulmonary-embolis__YZG878i`):
  - `verifier/reward.txt == 0.0`, `result.json` `exception_info == null`, `n_errors == 0`.
  - `verifier/results.json`: `3/6` checks passed (rejected cleanly on `vng_non_stub` and `scores_non_stub`).
- **Independent Ground-Truth Spot-Checks** (executed in `bmebench-base-neuro-signal:arm64` against `environment/` and `tests/`):
  1. **Acceptance Table Parity**: All `12 × 6` regime limits and `6` pooled limits in `tests/generator.py` match `environment/CONTRACT.md` 100% identically.
  2. **Discrete Gaussian PSF Rule**: `generator.gaussian_kernel_1d` and `blur_rows_nearest` strictly obey `floor(4*sigma + 0.5)` truncation, unit normalization, and nearest-end continuation.
  3. **Qanadli/Mastora Boundary Semantics**: Confirmed exact non-terminal `peak == 0.25` does not early-stop Qanadli traversal, `peak > 0.25` stops traversal, terminal `0.25` yields `0.5`, Mastora thresholds `[1e-6, 0.25, 0.5, 0.75, 1.0]` match `CONTRACT.md`, and `pipeline.indices` matches `ref_checks.independent_indices` to `< 1e-15`.
  4. **Shift Sign Convention, Fusion Math & Block Rigidity**: Confirmed delayed index `4+j+d` aligns with `k-d` clamped sampling, `vn_g.Fusion` produces exact `pool + transit > 0` blood estimates, and 6-block equivalence partitions match `CONTRACT.md`.
  5. **Envelope Compliance**: Sampled trees across all 12 hidden regimes stay strictly inside `E in [23, 33]`, `spacing in [0.6, 1.2]`, `psf in [0.68, 1.80]`, `shifts in [-3, +3]`, `F in [0, 1]`, with nonempty patent cells (`F == 0`).

---

## 6. Verdict
All mandatory gates pass with zero defects (`score = 96`). Approved as **`ready_for_luna`**.
