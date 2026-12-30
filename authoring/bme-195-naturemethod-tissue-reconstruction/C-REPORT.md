# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 2)

**Task ID:** `bme-195-naturemethod-tissue-reconstruction`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu` (offline CPU execution)  
**Audit Verdict:** `ready_for_luna`  
**Score:** `97 / 100`  
**Real Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — PASS

- **`seed_spec.json`:** `pub_year = 2026` (`in (2025, 2026)`), venue `Nature Methods`, DOI `10.1038/s41592-026-03332-2`, official repository `https://github.com/mlbio-epfl/luna`, pinned `head_sha = 64f10eb55a4cdc862c0535051a1fe042ab2ceadc`.
- **Full-text artifacts on disk:**
  - `authoring/bme-195-naturemethod-tissue-reconstruction/paper.pdf`: valid PDF (`PDF document, version 1.7, 22 page(s)`).
  - `authoring/bme-195-naturemethod-tissue-reconstruction/paper.txt`: `129,176` bytes / `4,409` lines (`>= 14,000` chars).
- **`PROVENANCE.md` mapping:** Maps concrete paper sections, figures, and equations (`paper.txt` lines 78–198, 720–769, 1713–1785, 2180–2233, 2685–2995) directly to verified upstream repo files (`models/model.py`, `models/transformer.py`, `models/self_attention.py`, `utils/diffusion_model/diffusion/diffusion_utils.py`, `noise_model.py`, `sample/sample.py`, `utils/data/load.py`, `metrics/loss_function.py`, `metrics/evaluation_statistics.py`, `example/example_result/metadata_true.csv`), and explicitly documents Round-1 and Round-2 synthetic measurement extensions.
- **Official `upstream-repo/` verification & critical-path integration:**
  - `git rev-parse HEAD` confirmed exact match `64f10eb55a4cdc862c0535051a1fe042ab2ceadc`.
  - All cited upstream source files exist on disk.
  - `environment/models/sampling.py` integrates the genuine upstream AST-extracted diffusion schedule, centering, and reverse-sampling machinery (`remove_mean_with_mask`, `cosine_beta_schedule_discrete`, `NoiseModel`, `sample_zs_from_zt`, `iterate_sampling`).
  - `environment/models/self_attention.py` and `environment/models/model.py` preserve the upstream `SelfAttention` (`transform_positions_for_attention`, `transform_node_features`) and `Model.forward` architecture on the critical execution path.
  - `tests/geometry.csv` contains all `3,780` real spatial coordinate + cell-class rows extracted from `upstream-repo/example/example_result/metadata_true.csv` (`3,781` lines including header).
  - Role B verified `standalone-bypass == 0.0` (`out_r2_c2_standalone_bypass`, `12/41` checks passed; fails `isolation_and_runtime`, all 4 regimes, `pooled_metrics`, and `replay_and_invariance`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`):** Comprehensive case-insensitive regex audit confirmed **zero** occurrences of paper title, authors, venue (`Nature Methods`), DOI (`10.1038/s41592-026-03332-2`), repository/brand names (`luna`, `mlbio`, `epfl`, `infoscience`), dataset names (`MERFISH`, `Slide-tags`), arXiv/bioRxiv IDs, or GitHub/GitLab URLs. No task-root `README.md` exists.
- **Local infrastructure & mirror hygiene (entire `tasks/bme-195-naturemethod-tissue-reconstruction/` tree):** **Zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **License isolation:** Upstream MIT license notice resides exclusively in `tests/LICENSE`, outside the Docker build context (`environment/`).
- **`task.toml` hygiene:** Verified `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity Gate — PASS

- **Authentic computational spatial biology task:** Reconstructs spatial tissue coordinates and local cellular neighborhoods across an irrevocable 3-exposure closed-loop assay combining:
  - Anisotropic multi-scale Gaussian process molecular residual fields with class/lane confounding and pairwise barcode spill (`mix`),
  - Coupled non-rigid unit-Jacobian shear deformations `H_1, H_2, H_3` and persistent individual nuclear displacements `(U, W)` (`B = H_1(R+U)`, `C = H_2(R-kU+W)`, `D = H_3(R+0.40U-1.25W)`),
  - Online irreversible per-query label reservoir depletion steered by committed maps `P_8, P_5, P_2`,
  - Saturating Binomial proximity counts with cross-pass pre-spill pair memory (`carry = 0, 0.24, 0.34`), shared log-normal avidity `V`, and varying barcode spill `T`,
  - Periodic interferometric optical quadratures (`fringe = T @ [cos, sin] + E_opt`) without cycle indices,
  - Exact 8-step reverse-diffusion coordinate transition (`1 -> 0`) via `NoiseModel` / `iterate_sampling`.
- **Container & resource compliance:**
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, retains default root user, sets single/dual-thread BLAS/Torch env vars, copies only clean workspace files, and requires zero network access (`gpus = 0` CPU execution; no `docker-compose.yaml` required).
  - Combined grader + worker peak RSS in native Harbor oracle run is `601.52 MiB` (`46.30 MiB` + `555.22 MiB`), well within the `<= 3072 MiB` (`3 GiB`) limit.
  - 100% offline deterministic (`repeat_determinism max_abs_diff = 0.0`).

---

## 4. Anti-Shortcut, Fairness & Fast-Convergence Gate — PASS

- **Non-triviality & no recipe leak:** The coupled inverse problem is non-convex (multi-modal GP-LVM, periodic optical fringe phase ambiguity, nonlinear shear inversion, coupled depletion/memory/avidity). `environment/CONTRACT.md` states only the interface, forward observation laws, constraints, and evaluation rules — zero solver recipes, optimization schedules, or Fisher/Laplace approximations are leaked.
- **100% fairness & headroom:** Every tested metric, coordinate convention, dtype (`float64`/`int64`), scalar shape `()`, tie-break rule, replay tolerance, and ceiling in `tests/limits.py` and `tests/verify_suite.py` is explicitly specified in `instruction.md` + `environment/CONTRACT.md`. All 25 continuous SLAs (4 regimes × 5 metrics + 5 pooled) have **`15.36% – 20.92%`** oracle headroom (`>= 15%` throughout), with zero flaky host-load microbenchmarks.
- **Discrimination across `>= 3` hidden regimes + Round-1 regression check:** Verified all 5 Role B control receipts in `authoring/bme-195-naturemethod-tissue-reconstruction/b-controls/out_r2_*`:
  - `out_r2_c1_nop`: `reward = 0.0` (`3/5`, fails `workspace_integrity`).
  - `out_r2_c2_standalone_bypass`: `reward = 0.0` (`12/41`, fails `isolation_and_runtime`, all 4 regimes, `pooled_metrics`, `replay_and_invariance`).
  - `out_r2_c3_decoupled_naive`: `reward = 0.0` (`16/41`, fails all 4 regimes and `pooled_metrics`).
  - `out_r2_c4_strong_competent_baseline`: `reward = 0.0` (`21/41`) — directly inspected `b-controls/r2_c4_strong_competent_baseline/{self_attention.py,model.py}` and confirmed it is a genuinely strong 405-LOC Round-2 sequential MAP implementation (exact GP-LVM panel MAP, exact Binomial/spill/carry, exact optical fringe phase-locking, OLS shears, exact 3-pass `(R,U,W)` linear elimination, exact `1->0` sampler inversion); it passes integrity, isolation, replay, and illumination, yet fails 4/5 metrics in **all 4 regimes** and **`pooled_metrics`**.
  - `out_r2_c5_r1_archived_winner`: `reward = 0.0` (`20/41`) — Round-1 `gpt-6.2-sol medium` winning strategy (`HARBOR-SOL62M-R1.json`) fails **all 4 regimes**, **`pooled_metrics`**, and `recovery_causality_and_assimilation`.
- **Oracle cleanliness:** Inspected `solution/solve.sh`, `solution/encoder`, and `solution/readout` — zero references to `/tests/`, zero seed peeking or state tampering; pure scientific GP-LVM + coupled multi-pass L-BFGS-B MAP inference + exact `1->0` diffusion transition inversion.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts — PASS

Inspected native Harbor 0.28.0 artifacts directly (no redundant `harbor run` needed):

- **Oracle (`synth/b-verify-jobs/bme-195-naturemethod-tissue-reconstruction-oracle/bme-195-naturemethod-tissue-reco__Ds86n3c`):**
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: 1723cc3f5a347913130a1c92ae7514f9d5b1735928e4d894d06df9687a5b93d7`
  - `verifier/results.json`: **`41 / 41` checks passed** across all 8 families (`240` regime sections + `8` replay sections = `248` sections), verifier wall time **`125.604 s`** (`<= 570 s`, `4.78×` timeout margin against `600 s`), combined peak RSS **`601.52 MiB`** (`<= 3072 MiB`).
  - Timestamp (`2026-12-30 19:13:34 +0800`) is strictly after all task file edits (`verify_suite.py` `19:11:02`, `hidden_regimes.py`/`worker.py` `19:01:18`, `CONTRACT.md`/`limits.py` `18:53:13`, `solution/readout` `18:30:03`).
- **Nop (`synth/b-verify-jobs/bme-195-naturemethod-tissue-reconstruction-nop/bme-195-naturemethod-tissue-reco__VaDtLdV`):**
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, identical `task_checksum: 1723cc3f5a347913130a1c92ae7514f9d5b1735928e4d894d06df9687a5b93d7`.
  - `verifier/results.json`: `3 / 5` checks passed, cleanly aborted at `workspace_integrity` (`self_attention.py` and `model.py` unmodified).
  - Timestamp (`2026-12-30 19:11:06 +0800`) is strictly after `verify_suite.py` (`19:11:02`).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`) — PASS

Spot-checked four high-stakes hidden verifier invariants directly against `CONTRACT.md`:

1. **Workspace SHA-256 hashes & ceilings (`tests/limits.py` vs `environment/` & `CONTRACT.md`):**
   - Verified all 5 `sha256sum` digests of `environment/models/*.py` match `IMMUTABLE_SHA256` and `STARTER_EDITABLE_SHA256` byte-for-byte.
   - Verified all 25 regime & pooled ceilings match the `CONTRACT.md` table identically (`val <= lim`, float64 without rounding).
2. **Three-pass motion, addressing, depletion, pair memory & optical fringe physics (`tests/hidden_regimes.py` & `tests/verify_suite.py`):**
   - Verified `B = H_1(R+U)`, `C = H_2(R-kU+W)`, `D = H_3(R+0.4U-1.25W)` with `|B|, |C|, |D| <= 0.94`, `W ~ N(0, 0.032^2)`, `scan` grid `linspace(-0.6, 0.6, 24)` + `N(0, 0.004^2)`, `widths = (w, 0.8w, 0.62w)`, `depletion = (0.45, 0.48, 0.50)`, `carry = (0, 0.24, 0.34)`, `log V ~ N(0, 0.28^2)`, `mix` diagonal `>= 0.65 >= 0.64`, and `fringe = T @ [cos, sin] + N(0, scatter^2)` all match `CONTRACT.md` verbatim.
3. **Contact-loss tie-breaking (`tests/hidden_regimes.py:40-54`):**
   - Computes squared Euclidean distance over queries only, sets diagonal to `np.inf`, and uses `np.argsort(d2, axis=1, kind="stable")[:, :8]` so exact ties deterministically resolve by smaller query index — exact match with `CONTRACT.md`.
4. **Causality & assimilation replay indexing (`tests/verify_suite.py:424-441`):**
   - `hold=recorded` keeps all optical fringes fixed while perturbing only one pass's count RNG stream; checks prefix preservation `<= 1e-9` (`trace[0]` for broad, `trace[0..3]` i.e. `P_8..P_5` for narrow, `trace[0..6]` i.e. `P_8..P_2` for recovery) and target response `> 1e-6` (`P_5`, `P_2`, `F`) — exact match with `CONTRACT.md`.

---

## 7. Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, discrimination, and native Harbor 0.28.0 checks pass with **zero real defects** and a quality score of **`97 / 100`**. Approved as **`ready_for_luna`**.
