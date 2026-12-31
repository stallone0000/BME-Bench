# Role C Independent Engineering, Real-Systems & Anonymity Audit Report · Round 1

- **Task ID**: `bme-297-miccai-pulmonary-embolism-risk-str`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only)
- **Round**: `1` (post-Round-0 strengthening)
- **Audit Decision**: **`ready_for_luna`**
- **Quality Score**: **`97 / 100`**
- **Defects Found**: **`0`**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Status | Evidence Verified |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2026`, venue `MICCAI`, DOI `10.1007/978-3-032-38172-9_47` |
| Local `paper.pdf` valid on disk | **PASS** | `authoring/.../paper.pdf` → PDF document, version 1.7, 11 pages (`1.1 MiB`) |
| Local `paper.txt` `>= 14,000` chars | **PASS** | `authoring/.../paper.txt` → `30,022` bytes (verified full text matches paper title, authors, abstract, and `creatis-myriad/GENESIS`) |
| Local `upstream-repo/` matches `head_sha` | **PASS** | `git rev-parse HEAD` = `5fc459882db377f4f62f8df8503c7146e2040fc9` (exact match to `seed_spec.json`), origin `https://github.com/creatis-myriad/genesis` |
| `PROVENANCE.md` section-to-repo mapping | **PASS** | Maps `§2.1`, `Fig. 1`, `§2.2`, `Fig. 2c`, `§3.1–4`, `Tables 1–4` to `src/genesis/data/utils/networkx.py`, `models/gnn/vn_g.py`, `analysis/config.py`, `analysis/scores/qanadli.py`, `analysis/scores/mastora.py`, plus Apache 2.0 attribution and Round 1 extensions |
| Substantive upstream code on critical path | **PASS** | `environment/vn_g.py` integrates `networkx_line_graph` and `Fusion.forward` (`VN_Gv2_MessagePassing`); `environment/scores.py` integrates `ArteryLevel`, `networkx_find_root`, `qanadli`, `_is_terminal`, `_count_terminal_descendants`, `DEGREE_THRESHOLDS`, and `mastora`. `pipeline.solve` and `pipeline.indices` invoke all of them on the critical path, enforced by byte-exact prefix SHA-256, pre/post bytecode signatures, and live spy checks (`ctrl2_bypass = 0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/pipeline.py`, `environment/scores.py`, `environment/smoke.py`, `environment/vn_g.py`):
  - **PASS** — Zero paper title, author surnames, venue (`MICCAI`), DOI, arXiv/bioRxiv ID, institution names, or GitHub/GitLab URLs. (`environment/LICENSE` contains clean generic Apache 2.0 license terms with no copyright holder attribution.)
- **Host / environment hygiene** (entire `tasks/bme-297-miccai-pulmonary-embolism-risk-str/`):
  - **PASS** — Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs.
- **`task.toml` compliance**:
  - **PASS** — `author_name = "BME-Bench"`, `category = "T11_BHI"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `network_mode = "no-network"`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` block.
- **Handoff digest integrity**:
  - **PASS** — All 9 SHA-256 digests in `PUBLIC-HANDOFF.md` match the actual files on disk byte for byte.

---

## 3. Real-BME-Systems Authenticity & Container Gate

- **Biomedical Engineering Authenticity**: **PASS**. The task couples genuine upstream pulmonary vascular-graph biomarkers (`vn_g.py` line-graph transform + virtual-node blood-pool fusion, `scores.py` Qanadli territorial first-obstruction traversal + Mastora central/peripheral/global anatomical grading) with a non-trivial paired dual-pass CTPA inverse problem: joint scanner-space dark/bright band shadow separation, 6-block respiratory motion registration under wall calibration/distortion/readout noise, longitudinal enhancement drift, transient contrast dilution/mixing, asymmetric axial Gaussian PSF deconvolution, signed streak rejection, and severe single-pass NaN dropout. Not a JSONL stdin/stdout puzzle and not a generic `model.fit()` wrapper.
- **Container & Runtime Compliance**: **PASS**. `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), runs 100% offline deterministically on CPU, and peaks at `561,340 KiB` (`548.2 MiB`, `5.6×` below the `3 GiB` cap).

---

## 4. Anti-Shortcut, Fairness, Headroom & Baseline Discrimination Audit

- **Anti-shortcut & Contract Cleanliness**: **PASS**. Problem is neither self-fuzzable nor self-certifiable; `CONTRACT.md` specifies coordinates, forward physics, observation envelope, metric formulas, and thresholds cleanly without leaking closed-form solution recipes.
- **100% Fairness**: **PASS**. Every tested invariant, sign/clamping rule, PSF definition, score formula, regime count (`1792, 896, 896, 896`), equal-regime pooling rule, determinism/equivariance tolerance, boundary condition, and acceptance ceiling is explicitly stated in `instruction.md` + `environment/CONTRACT.md`.
- **Oracle Cleanliness**: **PASS**. `solution/solve.sh`, `solution/shadow.py`, `solution/vn_g.inc`, and `solution/scores.inc` are self-contained, do not access `/tests/` or external state, and preserve fixed prefixes byte for byte.
- **Fair Oracle Headroom (`>= 15%` across all continuous metrics)**: **PASS**. All 30 continuous metrics (4 regimes × 6 axes + 6 pooled axes) pass with `15.78% – 27.75%` headroom (all 6 pooled axes `17.42% – 23.39%`). Worker execution time is `29.678 s` vs `540 s` cap (`18.2×` headroom).
- **Independent Verification of Role B's Discrimination Matrix (`authoring/.../b-controls/r1/`)**: **PASS**. Directly inspected all 6 control `results.json` logs:
  - `ctrl1_nop`: `reward = 0.0` (`78/107`, fails 2 non-stub checks + 25/30 continuous axes + 2 non-triviality checks)
  - `ctrl2_bypass`: `reward = 0.0` (`71/107`, fails tamper/integrity checks + 30/30 continuous axes)
  - `ctrl3_decoupled_naive`: `reward = 0.0` (`77/107`, fails 30/30 continuous axes)
  - `ctrl4_strong_competent`: `reward = 0.0` (`78/107`, classical ray-binned shadow + Huber block reg + Tikhonov NNLS baseline fails 29/30 continuous axes across all 4 regimes)
  - `ctrl5_r0_winner`: `reward = 0.0` (`77/107`, archived Round 0 winning `gpt-6.2-sol medium` solution fails 30/30 continuous axes across all 4 regimes)
  - `ctrl6_upgraded_r0`: `reward = 0.0` (`100/107`, frontier-upgraded Round 0 solution fails `S` across all 4 regimes + pooled, plus `R1 D` and `R1 I` — 7/30 axes failed across all 4 regimes)

---

## 5. Native Harbor 0.28.0 Receipts Verification (No Redundant Re-Run)

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle receipt** (`bme-297-miccai-pulmonary-embolism-risk-str-oracle/bme-297-miccai-pulmonary-embolis__LUkVxbu`):
  - Timestamps: `2026-12-31T12:26:04Z` – `12:26:53Z` (strictly after all `tasks/` file modifications ending at `12:10:01Z`)
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/reward.txt`: `1.0`
  - `verifier/results.json`: `107/107` checks passed across all 8 hidden families (`4,480` scored trees + `12` invariance + `10` boundary + `1` anti-bypass probe = `4,503` trees), `elapsed_sec = 29.678`, `peak_rss_kib = 561,340`
- **Nop receipt** (`bme-297-miccai-pulmonary-embolism-risk-str-nop/bme-297-miccai-pulmonary-embolis__sJKPPBN`):
  - Timestamps: `2026-12-31T12:27:02Z` – `12:27:34Z`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/reward.txt`: `0.0`
  - `verifier/results.json`: `78/107` passed, `29` failed (including `vn_g.py_suffix_nonstub`, `scores.py_suffix_nonstub`, and 25/30 continuous metrics)

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Delayed-Pass Sign & Clamping Convention**: `CONTRACT.md` specifies reference index `4+j`, matching delayed index `4+j+d`, and delayed sampling at `clip(k-d, 0, 39)`. `phantom_gen.py` computes `src_idx = np.clip(k_idx - d_true[:, None], 0, 39)` and `pipeline.align` slices `4 + np.arange(32) + shifts[:, None, None] * [0, 1]`, canceling `d` cleanly. **Exact match.**
2. **Truncated Axial Gaussian PSF & Nearest-End Continuation**: `CONTRACT.md` specifies `abs(t) <= floor(4*psf + 0.5)` normalized to unit sum with nearest-end continuation. `phantom_gen.py::_psf_matrix` computes `half = int(math.floor(4.0 * sigma + 0.5))`, normalizes `exp(-0.5 * (t / sigma)**2)`, and maps `cols = np.clip(rows - lag, 0, width - 1)`. **Exact match.**
3. **Territorial Qanadli (`Q`), Anatomical Mastora (`C, P, G`), and `I`/`V`/`B` Losses**: `integrity.py::ref_indices_and_grades` implements strict `> 0.25` early-stop on root-to-leaf path (nonterminal `== 0.25` does not stop traversal) with left-inclusive terminal bins (`< 0.25 -> 0`, `[0.25, 0.75) -> 0.5`, `>= 0.75 -> 1.0`), matching both `CONTRACT.md` and upstream `scores.py::qanadli` within `1e-12`. Mastora 5-threshold grading `[1e-6, 0.25, 0.5, 0.75, 1.0]`, loss `I = 0.25*(|ΔQ| + (|ΔC|+|ΔP|+|ΔG|)/3) + 0.5*mean(|Δgrade|)`, loss `V = 0.5*(|ΔV| + sum(|ΔV_edge|))`, and zero-padded first-difference boundary loss `B` match `CONTRACT.md` verbatim. All 30 ceilings in `verify_main.py::CEILINGS` and all 3 fixed prefix SHA-256 digests in `integrity.py` match `CONTRACT.md` and `environment/` verbatim. **Exact match.**

---

## 7. Verdict

All mandatory authenticity, grounding, anonymity, fairness, headroom, anti-shortcut, baseline discrimination, and native Harbor 0.28.0 verification gates pass with **0 defects** and score **97/100**. Approved as **`ready_for_luna`**.
