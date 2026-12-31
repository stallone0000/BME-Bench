# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-237-ismb-fast-and-scalable-wasserstein`, Round 2)

**Auditor**: Role C (Independent Quality, Real-BME-Systems Authenticity & Anonymity Auditor)  
**Task ID**: `bme-237-ismb-fast-and-scalable-wasserstein` (`T05_CSB`, stack `compbio-gpu`, Round 2)  
**Verdict**: **`ready_for_luna`** — **Score: `96 / 100`** (0 real defects)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)

| Check | Evidence Verified on Disk | Status |
|---|---|---|
| Publication Year | `seed_spec.json` confirms `pub_year: 2025` (ISMB 2025; arXiv:2411.00614v2, 21 Apr 2025) | PASS |
| Full-Text Paper Artifacts | `authoring/.../paper.pdf` exists (1.3 MB, valid PDF v1.5, 5 pages); `paper.txt` exists (`58,251` bytes `>= 14,000` chars) | PASS |
| Provenance Mapping | `PROVENANCE.md` maps Paper Sections/Equations/Figures (Eqs. 1–6, 9–16; Figs. 1–4; Discussion) to exact upstream files & line ranges (`w1ot/layers.py`, `w1ot/models.py`, `w1ot/ot.py`, `w1ot/eval.py`, `Experiments/*.py`) and documents Round 1 & Round 2 benchmark extensions | PASS |
| Official Upstream Repo | `authoring/.../upstream-repo/` exists with verified `git rev-parse HEAD == 4598d6c51636d1e1a9d04dab0aff2006ceac44ac` (exact match to `seed_spec.json`) | PASS |
| Critical-Path Integration | `environment/panel/layers.py` (`GroupSort`, `CayleyLayer`, `cayley`), `panel/models.py` (`LBNN`), and `panel/geometry.py` (`Geometry` computing `score = -phi(x)`, `direction = -grad phi(x)`, `transport(steps)`) preserve the upstream Wasserstein-1 1-Lipschitz neural potential on the critical execution path. Verified `standalone_bypass == 0.0` (caught by `construction_and_geometry_probe` + 25 SLA failures). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance / Infra Leak Audit (PASS)

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`, including `LICENSE`)**: Recursive case-insensitive regex audit confirmed **zero** occurrences of paper title, authors (`Yanshuo`, `Zhengmian`, `Wei Chen`, `Heng Huang`), venue (`ISMB`), DOI, arXiv/bioRxiv ID (`2411.00614`), upstream repo/org (`w1ot`, `poseidonchan`), or GitHub/GitLab URLs.
- **Full Task Directory (`tasks/bme-237-ismb-fast-and-scalable-wasserstein/**`)**: Recursive regex audit confirmed **zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: Verified `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 720.0`, `agent.timeout_sec = 3600.0`.
- **Workspace Purity**: `tests/ref_env/` matches `environment/` immutable files byte-for-byte (`diff -rq` clean). Zero stray control scripts or authoring notes under `tasks/`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering Computation**: Couples the upstream Wasserstein-1 1-Lipschitz neural transport geometry (`LBNN` with `CayleyLayer` orthogonal parameterizations, `GroupSort` activations, and autograd transport rays) to a genuine single-cell pulse–wash–rechallenge imaging deconvolution and mechanistic kinetic inverse problem (Hill-driven irreversible lag-compartment ODE, 48-marker log-intensity space, dual noisy binned optical detectors with unobserved switching AR(1)/reset offsets and phenotype-dependent capture-efficiency selection, 3-well pooled dose mixtures, carryover residue, and post-binning pairwise barcode bleed). Not a toy JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Dockerfile & Resource Bounds**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, caps BLAS/OpenMP/MKL/PyTorch threads to 2, requires no GPU (`gpus = 0`), executes 100% offline deterministically, and stays well within the `<= 3 GiB` memory budget (`809.28 MiB` peak RSS in Harbor oracle run).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit (PASS)

- **Non-Triviality & Zero Recipe Leaks**: The problem is a coupled non-convex causal inverse problem over paired barcode lanes with unobserved latent state resets and zero lookahead. `environment/CONTRACT.md` specifies every physical law, streaming protocol detail, invariant, metric formula, and threshold cleanly without leaking solver architecture (no mention of Levenberg-Marquardt, joint Fisher scoring over paired lanes, DCT-II basis order, or isotonic projection).
- **Oracle Integrity (`solution/solve.sh`, `solution/fit.py`)**: `solve.sh` copies `fit.py` to `/workspace/panel/ot.py`. `fit.py` uses only supplied input arrays and `Geometry`, never touches `/tests/` or external resources, and solves the joint paired-lane likelihood deterministically on CPU.
- **Fair Oracle Headroom**: Across all 30 continuous SLA metrics (4 regimes × 6 metrics + 6 pooled metrics), Harbor `oracle` achieves **`+19.78%` to `+34.44%` headroom** (`>= 15%` requirement satisfied on every axis; minimum is `crowded_wells_flux` at `+19.78%`), with zero flaky host-load microbenchmarks (`76.50 s / 600 s` scored wall time; `95.62 s / 720 s` total verify time = `7.53x` timeout margin).
- **Adversarial Wrong-Control Discrimination (`authoring/.../b-controls/`)**: Independently verified all 5 archived control results:
  1. `nop` (starter): `0.0` (`14/39` passed, fails 25/30 SLAs across all 4 regimes & pool).
  2. `standalone_bypass`: `0.0` (`13/39` passed, fails `construction_and_geometry_probe` + 25 SLAs).
  3. `decoupled_static_naive`: `0.0` (`9/39` passed, fails 30/30 SLAs across all 4 regimes & pool).
  4. `strong_competent_baseline`: `0.0` (`9/39` passed, fails 30/30 SLAs across all 4 regimes & pool). Verified `ctrl_strong_competent.py` is a genuinely competent 260-line implementation (full ODE + analytical sensitivities, Numba bin integration, both detectors, carry, 2×2 bleed, smooth rank modes, isotonic order preservation) that fails solely due to 2-stage reference-only MAP nuisance calibration with AR(1) smoothing rather than joint treated+reference optimization.
  5. `r1_winner` (archived Round 1 `gpt-6.2-sol medium` winning solution): `0.0` (`9/39` passed, fails 30/30 SLAs decisively).

---

## 5. Independent Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

Spot-checked three subtle hidden verification components directly against `environment/CONTRACT.md`:

1. **All 6 Error Metrics, Aggregation & 30 Ceilings (`tests/verify.py:397-417, 63-102, 731-759`)**:
   - Confirmed exact mathematical agreement for `Miss`, `Work`, `Local` (sorted along untreated `rank_order`), `Dose` (`np.diff` along dose axis), `Flux` (`e - e_prev` with `e_-1 = 0`), and `Excess`.
   - Confirmed arithmetic average over 2,800 gate-intervals per regime (`5 plates × 5 epochs × 112 gates`), pooled RMS across the 4 regime means, unrounded `<=` comparison, and digit-for-digit match across all 30 ceilings in `CEILINGS` vs `CONTRACT.md`.
2. **Event Law Ordering: Selection, Early Read, Carry & Post-Binning Bleed (`tests/assay_gen.py:418-455`)**:
   - Confirmed `w_i = softmax(sum_{m=1..3} b[m] cos(m pi r_i))` with `r_i = (rank_i + 0.5)/N`; exact read distance at `u = fraction * dt` on even tracks `[0,2,4,6,8]`; Gaussian CDF bin integration retaining both infinite tails via `scipy.special.ndtr`; carryover `L_t = (1 - carry) H_t + carry H_(t-1)` using immediately preceding fresh `H_(t-1)` only (`H_prev = H_t`); post-binning pairwise barcode mixing `Q_t[g] = (1 - bleed[g]) L_t[g] + bleed[g] L_t[g ^ 1]`; and untreated reference without carry or bleed.
   - Confirmed all regime parameter ranges (`state_std`, `p_reset`, `rho`, `carry_range`, `sigma_range`, `ref_total_range`, `fractions`, `bleed`, treated counts `18k–22k`) lie squarely within `CONTRACT.md`'s published specification.
3. **Isolation, Equivariance & Unrepaired Physical Invariants (`tests/verify.py:356-394, 514-567`)**:
   - Confirmed `tests/test.sh` enforces `chmod 700 /tests`, stages only byte-verified `ref_env/` + `/workspace/panel/ot.py`, and executes all probes and the 20-plate synchronous stream as unprivileged `nobody`.
   - Confirmed Run 1 (`B`, then `A` with reversed cell axis) vs Run 2 (`A`, then `B`) checks both order independence and cell-relabeling equivariance (`<= 1e-8`, 120 s limit each), and physical invariants check bounds `[0,3]`, `y >= 0`, dose/time monotonicity, and rank-order preservation (`<= 1e-8`, with direct `LBNN` evaluation on epoch 4 and whenever bounds are violated).

---

## 6. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)

Inspected Role B's native Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` and verified both runs post-date the final modifications to `tests/assay_gen.py` and `tests/verify.py` (`14:29:06 +0800`):

- **Oracle (`bme-237-ismb-fast-and-scalable-wasserstein-oracle/bme-237-ismb-fast-and-scalable-w__Ddp5o5t`)**:
  - Finished `2026-12-31T06:31:13Z` (`14:31:13 +0800`); `exception_info: null`.
  - `verifier/reward.txt`: **`1.0`**.
  - `verifier/results.json`: **`39/39` passed** across all 8 hidden families; `total_verify_sec = 95.615 s` (`76.498 s` scored stream + gen, `809.28 MiB` peak RSS); max invariant violations `<= 6.22e-15`; equivariance max diff `0.00e+00`; SLA headroom `+19.78%` to `+34.44%`.
- **Nop (`bme-237-ismb-fast-and-scalable-wasserstein-nop/bme-237-ismb-fast-and-scalable-w__EVs2D5L`)**:
  - Finished `2026-12-31T06:31:58Z` (`14:31:58 +0800`); `exception_info: null`.
  - `verifier/reward.txt`: **`0.0`**.
  - `verifier/results.json`: **`14/39` passed (`25/39` failed)** across all 4 regimes and pooled SLA; `total_verify_sec = 20.540 s`; `peak_rss_mib = 553.15 MiB`.

---

## 7. Final Decision

All mandatory Iron Law, Real-BME-Systems Authenticity, Anonymity, Fairness, Anti-Shortcut, Wrong-Control, and Native Harbor 0.28.0 receipt checks pass with **zero defects**. Approved as **`ready_for_luna`** with score **`96 / 100`**.
