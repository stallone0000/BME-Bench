# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-243-naturemethod-opendvp-an-experiment`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`gpus = 0`, CPU offline)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Defects Found**: `0`

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification (Iron Law)

| Check | Status | Verified Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json` records `pub_year = 2026` (*Nature Methods* 23, 2250–2262, online 22 Oct 2026, DOI `10.1038/s41592-026-03262-z`). |
| `paper.txt` exists & `>= 14,000` chars | **PASS** | `authoring/.../paper.txt` resolves cleanly to `111,657` bytes of full text; verified header and Methods TNBC passages at lines `2784–2795` and `3005–3025`. |
| `paper.pdf` exists & valid PDF | **PASS** | `authoring/.../paper.pdf` resolves to a valid `15 MiB` PDF (`PDF document, version 1.4, 28 page(s)`). |
| `PROVENANCE.md` Paper → Repo map | **PASS** | Concrete section/figure/Methods mapping (Fig. 1e, Ext. Data Fig. 1g, Figs. 5a–e, 6a–o, Ext. Data Figs. 5d–e, 6c–f, Methods TNBC) to exact `src/opendvp/` modules (`io/DIANN_to_adata.py`, `tl/filter_features_byNaNs.py`, `tl/impute_gaussian.py`, `tl/spatial_autocorrelation.py`). |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` returns `0981b0bfe7ccf0444f936943e3a2071213847921`, matching `seed_spec.json` and `PROVENANCE.md` verbatim. |
| Critical-path source-code integration | **PASS** | Direct `diff -u` confirms `environment/import_matrix.py`, `environment/coverage_qc.py`, and `environment/recovery.py` embed the genuine upstream `DIANN_to_adata`, `filter_features_byNaNs`, `impute_gaussian`, and `floats_to_str` implementations (anonymizing only `opendvp.utils.logger` to stdlib `logging`). `pipeline.analyze()` executes them on every case; `tests/grade.py` locks SHA-256 digests, protected prefixes, code origin, and pre/post bytecode identity (`control2_bypass` proved `standalone-bypass == 0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Automated scan across `tasks/bme-243-naturemethod-opendvp-an-experiment/`**:
  - `0` matches for paper title, `opendvp`, all 13 author surnames (`Nimo`, `Fritzsche`, `Valdes`, `Trinh`, `Pentimalli`, `Klingeberg`, `Schallenberg`, `Klauschen`, `Herse`, `Florian`, `Rajewsky`, `Coscia`), venue (`Nature Methods`), DOI (`10.1038/s41592`), `edoc.mdc`, `github.com`/`gitlab`, `arxiv`/`biorxiv`.
  - `0` matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.
- **Workspace hygiene**: No symlinks, archives, or task-root `README.md` in `tasks/bme-243-naturemethod-opendvp-an-experiment/`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: **PASS**. Executes an end-to-end paired spatial proteomics DIA-NN → AnnData workflow (contaminant/NaN-gene filtering, multi-gene simplification, metadata alignment, niche-grouped 70% detection QC, run-dependent MS instrument response surface calibration across RT and opaque isolation windows, and biological log2 abundance reconstruction under nonlinear linear-scale 3-cell-type mixtures, spatial expression programs, focal hotspots, recurrence contrasts, MNAR/MAR/elution-gap missingness, and strictly positive co-eluting ion interference). Not an offline JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Container & Runtime Compliance**: **PASS**.
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64` and retains the default root user.
  - Runs 100% offline deterministically on CPU (`CUDA_VISIBLE_DEVICES=""`, 2 threads, unprivileged `nobody` worker with `python3 -I` and `/tests` `chmod 700`).
  - Resource footprint well within limits: peak RSS `0.2782 GiB <= 3.0 GiB`, worker wall time `17.85 s <= 500 s`, total verifier time `21.799 s <= 600 s` (27.5× timeout margin).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **No Shortcut / No Recipe Leakage**: **PASS**. Latent truth (`A_true`, `X_true`, `interf_mask`) is unobserved across 36 independent paired assays spanning 12 regimes. `environment/CONTRACT.md` specifies the physical/biological model, coordinate/unit conventions, edit boundaries, and metric definitions cleanly without revealing closed-form algorithmic recipes.
- **100% Fairness & Headroom**: **PASS**. Every hard invariant (`float64`, finite, `|A| <= 8`, `|mean(A, axis=0)| <= 1e-7`, `X in [0, 40]`, determinism `<= 1e-10` on repeat after all 36 assays with `np.random.seed(0)`, protected prefixes, world-readable `.py`), metric formula, and all 12 unrounded float64 ceilings are explicitly derivable from `instruction.md` + `environment/CONTRACT.md`. Oracle headroom spans **+15.04% to +21.02%** across all 12 pooled/worst continuous SLA axes (`>= 15%` everywhere, zero flaky host-load microbenchmarks).
- **Verified Strong Baseline Failures (`authoring/.../b-controls/`)**: **PASS**. Inspected both source code and `out_*/results.json` + `reward.txt`:
  - `control1_nop`: `0.0` (`44/56`, fails 12/12 SLAs)
  - `control2_bypass` (monkey-patching `DIANN_to_adata`): `0.0` (`5/6`, blocked by runtime dynamic-replacement check)
  - `control3_naive`: `0.0` (`44/56`, fails 12/12 SLAs)
  - `control4_strong` (alternating Huber RT+window IRLS + log-linear ridge + rank-8 SVD + global EB): `0.0` (`44/56`, fails all 12/12 SLAs across 12 regimes: response `0.0972/0.1236`, missing `0.2893/1.0619`, interference `0.1621/0.1871`, clean `0.1390/0.1655`, contrast `0.1579/0.4016`, spatial `0.2714/0.2796`)
  - `control5_spatial_strong` (Huber RT+window IRLS + within-slide RBF spatial smoothing + SVD + per-protein EB): `0.0` (`44/56`, fails all 12/12 SLAs across 12 regimes: response `0.0953/0.1213`, missing `0.4466/1.1362`, interference `0.3247/0.3392`, clean `0.2990/0.3152`, contrast `0.1737/0.4122`, spatial `0.1775/0.2190`)
- **`solution/solve.sh` Integrity**: **PASS**. Pure in-place scientific Python implementation appended after `def calibrate(` and `def recover(`; zero `/tests/` access, zero cheating or seed hardcoding.

---

## 5. Native Harbor 0.28.0 Receipts Verification (No Redundant Re-Run)

Directly inspected Role B's native Harbor 0.28.0 output directories (all task file mtimes `<= 23:14:29` strictly precede the Harbor runs at `23:16:28`–`23:17:39`, and both trials share identical `task_checksum = ca898264177f62478c2bb41d9f1956e3ea47277d4650a5486c35a85f5f24c7af`):

- **Oracle (`bme-243-naturemethod-opendvp-an-experiment-oracle/bme-243-naturemethod-opendvp-an__zJhtS2F`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `56 / 56` pass (`0` fail), all 12 regimes × 3 replicates executed, `determinism_ok = true` (`max_abs_diff A=1.503e-13, X=1.990e-13`), `worker_sec = 17.85`, `peak_rss_gib = 0.2782`, `verifier_total_sec = 21.799`.
  - Oracle SLA summary (pooled / worst vs ceilings):
    - `response`: `0.056970 <= 0.0705` (**+19.19%**) / `0.067534 <= 0.0815` (**+17.14%**)
    - `missing`: `0.099398 <= 0.1240` (**+19.84%**) / `0.106627 <= 0.1350` (**+21.02%**)
    - `interference`: `0.094690 <= 0.1180` (**+19.75%**) / `0.101773 <= 0.1275` (**+20.18%**)
    - `clean`: `0.084491 <= 0.1065` (**+20.67%**) / `0.092323 <= 0.1150` (**+19.72%**)
    - `contrast`: `0.042138 <= 0.0515` (**+18.18%**) / `0.055650 <= 0.0655` (**+15.04%**)
    - `spatial`: `0.092664 <= 0.1100` (**+15.76%**) / `0.113736 <= 0.1340` (**+15.12%**)
- **NOP (`bme-243-naturemethod-opendvp-an-experiment-nop/bme-243-naturemethod-opendvp-an__7TvjQ8f`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `44 / 56` pass, `12 / 12` SLA checks fail cleanly (`verifier_total_sec = 11.233`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **Niche-grouped 70% detection QC (`coverage_qc.py:84` vs `workload.py:786` vs `CONTRACT.md`)**:
   - `CONTRACT.md` specifies retaining proteins with `>= 70%` finite values in **any** niche combining both slides (`>= 51` of `72` sites). Both `coverage_qc.py` (`valid_count >= threshold * X_group.shape[0]`, `0.7 * 72 = 50.4` → `>= 51`) and `workload.py` (`valid_counts >= 0.7 * int(mk.sum())`) implement the exact same condition, and TSV NaN round-trip preserves finiteness identically.
2. **Directed 8-NN Moran's I & exact tie-breaking (`grade.py:224-252` vs `workload.py:424-441` vs `CONTRACT.md`)**:
   - `grade.py` computes float64 `np.hypot(dx, dy)` within each slide (`idx = np.where(slide == s)[0]`, strictly increasing original row index), uses stable `np.argsort(dist[a], kind="mergesort")[:8]` so exact Euclidean ties break by increasing original row index, assigns directed `1/8` weights, and guards zero denominators to `0.0`. `workload.py` explicitly creates exact grid ties (`grid_ties=True`, `theta=0.0`) on selected slides to exercise this contract rule.
3. **Response gauge, value bounds & digest locks (`grade.py:26-41, 255-275` vs `workload.py:740-745` vs `CONTRACT.md`)**:
   - Independently recomputed SHA-256 digests of `pipeline.py`, `import_matrix.py`, and protected prefixes of `coverage_qc.py` (6631 B) and `recovery.py` (5451 B): 4/4 byte-exact matches. `validate_prediction` enforces exact contract limits (`|A| <= 8.0`, `|mean(A, axis=0)| <= 1e-7`, `X in [0, 40]`, `float64`, finite), and `workload.py` guarantees `mean(A_true, axis=0) == 0`, `|A_true| <= 5.5`, and `X_true in [4.0, 36.0]`.

---

## Final Decision

All mandatory iron-law, anonymity, real-BME-systems authenticity, fairness, baseline-discrimination, and native Harbor 0.28.0 receipt checks pass with **0 defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
