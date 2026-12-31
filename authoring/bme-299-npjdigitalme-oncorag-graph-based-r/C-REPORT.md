# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-299-npjdigitalme-oncorag-graph-based-r`

**Verdict:** `ready_for_luna`  
**Audit Score:** `95 / 100`  
**Defects:** `0`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding Audit — PASS
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2026` (`npj Digital Medicine`, DOI `10.1038/s41746-026-03170-8`, medRxiv preprint `2026.03.05.26347717`), theme `T11_BHI`, stack `neuro-signal`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-299-npjdigitalme-oncorag-graph-based-r/paper.pdf`: Valid PDF 1.7 (`%PDF-1.7`), 21 pages, 1,577,312 bytes.
  - `authoring/bme-299-npjdigitalme-oncorag-graph-based-r/paper.txt`: 70,807 characters (2,097 lines, well above the 14,000-char minimum).
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified exact Git `HEAD` SHA `bd746d3e887b09bbbf8e2e02e87c0640e10a3fd6` (`https://github.com/pgsalome/oncorag`), matching `seed_spec.json` and `PROVENANCE.md`.
- **Paper-to-Code Crosswalk (`PROVENANCE.md`)**:
  - Maps §§2.1–2.3, §2.4.1, §2.4.2, §2.4.3 (including the top-5 scoring equation and residual graph-diffusion propagation `H_next = ReLU(alpha A H + (1-alpha) H_initial)`), §2.4.4, and §§2.5/3.1–3.3 (62% retrieval error breakdown) to concrete upstream files (`oncorag/graph/graph_builder.py`, `oncorag/retrieval/multi_stage.py`, `oncorag/rerank/graphrag_reranker.py`, `oncorag/llm/prompt_builder.py`, `oncorag/evaluation.py`, `oncorag/create_config.py`). All cited sections exist in `paper.txt` and all cited source files exist in `upstream-repo/`.
- **Substantive Critical-Path Integration**:
  - `environment/graph.py` directly integrates upstream `_edge_importance`, `_score_neighbor`, `structural_expand_subgraph` (`oncorag/retrieval/multi_stage.py`) and adapted `add_or_get_node`, `process_notes_to_graph` (`oncorag/graph/graph_builder.py`).
  - `environment/reranker.py` directly integrates upstream `GraphReranker.__init__`, `_build_adjacency`, and `_propagate` (`oncorag/rerank/graphrag_reranker.py`).
  - `tests/verify.py` executes unmodified `/opt/clinical/graph.py:retrieve` and `/opt/clinical/reranker.py:GraphReranker.score` live per chart, enforces byte-exact prefix immutability (2,535 chars before `def reconcile(self, case):`), verifies `GraphReranker.score` equivalence, and Role B proved `control2_standalone_bypass == 0.0` (8/32 checks).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — PASS
- Recursive case-insensitive scan across the entire `tasks/bme-299-npjdigitalme-oncorag-graph-based-r/` directory confirmed:
  - **Zero** paper title, `oncorag`, author names, venue, DOI, medRxiv/arXiv/bioRxiv IDs, or GitHub/GitLab URLs in `instruction.md`, `environment/**`, `task.toml`, `solution/solve.sh`, or `tests/**` (no task-root `README.md`).
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/LICENSE` contains only generic upstream PolyForm Noncommercial 1.0.0 terms without any repository, paper, or author identifiers.
  - `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T11_BHI"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and has **no** `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit — PASS
- **Authentic Biomedical Engineering Computation**: Combines patient-specific clinical oncology graph construction (`Patient`, `Note`, `Date`, `Accession`, `Sentence`, `GeneProtein` nodes; typed edges), relation-weighted two-hop structural expansion, and residual cosine-affinity graph diffusion with a retrospective multi-block molecular pathology reconciliation inverse problem (`B=8` shuffled 2-gene report batches, `K=5` tumor blocks, `L=14` low-pass somatic identity loci with purity/subclonality dilution, dropout, batch-correlated FFPE substitution artifacts, longitudinal date offsets/missingness/outliers, and clinically safe selective biomarker evidence release distinguishing `POS`/`VUS`/`NEG`/`NA`, `family`, and `planned` mentions). Neither a JSONL stdin/stdout puzzle nor a generic black-box ML wrapper.
- **Container & Offline Hygiene (`environment/Dockerfile`)**:
  - Builds from authorized `bmebench-base-neuro-signal:arm64` (verified `arm64`, default root user).
  - Copies `/workspace/` files and immutable reference copies (`graph.py`, `reranker.py`) to `/opt/clinical/`.
  - 100% offline deterministic CPU execution (`cpus = 2`, `gpus = 0`), peak estimated RSS `269.7 MiB` vs `3072 MiB` (`3 GiB`) budget (`11.4×` margin).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit — PASS
- **Non-Triviality & Zero Recipe Leakage**: `CONTRACT.md` specifies exact inputs, hard invariants, biological/clinical phenomena, and scoring definitions without leaking closed-form algorithms, hyperparameters, or magic weights.
- **Solution Cleanliness (`solution/solve.sh`)**: Replaces only `GraphReranker.reconcile` in `/workspace/reranker.py` (preserving exact 2,535-char prefix), uses pure deterministic statistical inference on `case` inputs, and never reads `/tests/` or external files.
- **Discrimination Controls (verified in `b-controls/results_final/*/results.json`)**:
  - `control1_nop`: `reward = 0.0` (`14/32`, fails 12/12 regimes, pooled Brier `0.8000`).
  - `control2_standalone_bypass`: `reward = 0.0` (`8/32`, fails prefix/score & 12/12 regimes, pooled Brier `1.5991`).
  - `control3_decoupled_naive`: `reward = 0.0` (`10/32`, fails 12/12 regimes, pooled Brier `0.4403`).
  - `control4a_strong_pairwise` (competent pairwise DNA + centered dates + register affinity + exact `S_5` + abstention): `reward = 0.0` (`10/32`, fails 12/12 regimes, pooled Brier `0.3068`, max adj Brier `0.3483`).
  - `control4b_strong_joint_no_offset` (full joint multi-batch EM without date-offset handling): `reward = 0.0` (`27/32`, fails `batch_date_offsets`, max adj Brier `0.2699`).
  - `control4c_strong_joint_no_abstain` (full joint multi-batch EM + date offsets + cross-batch affinity without abstention): `reward = 0.0` (`17/32`, fails 9/12 regimes, pooled FA `0.1024 > 0.072`, pooled Unsup `0.0634 > 0.049`).
  - Note: Role B's independent `blind_principled_reference` also passed 11/12 regimes and outperformed the oracle on `batch_date_offsets` (`0.0763` vs `0.1054`), missing only `accession_confusion_swaps` due to uncalibrated affinity weighting — further confirming fairness and absence of oracle overfitting.

---

## 5. Native Harbor 0.28.0 Receipt Verification — PASS
Inspected Role B's native Harbor 0.28.0 receipts directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (both executed strictly after the latest task file modification `verify.py` at `2026-12-31T19:13:36`):

| Run | Trial ID | `exception_info` | `reward.txt` | Checks | Charts | Verifier Time | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|
| Harbor `oracle` | `bme-299-npjdigitalme-oncorag-gra__x2nmLfC` | `null` | `1.0` | `32/32` | `6,144` | `65.57s` (`9.15×` < `600s`) | `269.7 MiB` |
| Harbor `nop` | `bme-299-npjdigitalme-oncorag-gra__KidEQis` | `null` | `0.0` | `14/32` | `6,144` | `47.69s` | `< 3072 MiB` |

- **Oracle Headroom (Verified from `verifier/results.json`)**:
  - Pooled: Link Brier `0.12732 <= 0.162` (`+21.4%`), Finding miss `0.11995 <= 0.156` (`+23.1%`), Negative miss `0.12178 <= 0.155` (`+21.4%`), False attribution `0.05703 <= 0.072` (`+20.8%`), Unsupported release `0.03329 <= 0.049` (`+32.1%`).
  - Max Adjusted Regime: Link Brier `0.15006 <= 0.182` (`+17.6%`), Finding miss `0.14421 <= 0.171` (`+15.7%`), Negative miss `0.14388 <= 0.175` (`+17.8%`), False attribution `0.07143 <= 0.088` (`+18.8%`), Unsupported release `0.04624 <= 0.069` (`+33.0%`).
  - All 10 continuous gates exceed the `>= 15%` fair headroom requirement, with zero flaky timing/host-load scoring terms.

---

## 6. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`) — PASS
1. **Prefix Immutability & Hard Invariants (`verify.py:424-509, 678-693`)**: Byte-exact 2,535-char prefix match before `def reconcile(self, case):` against `/opt/clinical/reranker.py`; `P` shape `(B,K,K)`, finite in `[0,1]`, row/column sums within `1e-6`; `Y` shape `(B,K,2)`, non-boolean integer, exact valid non-family/non-planned/non-NA sentence IDs matching exact gene and batch, 1-to-1 row exclusivity per batch — 100% consistent with `CONTRACT.md`.
2. **Loss Formulas, Aggregation & `/1.16` Allowance (`verify.py:42-59, 558-568, 868-928`)**: Numerators and denominators are summed across charts before division; zero denominators return `0.0`; unrounded inclusive `<=` comparisons match all 10 `CONTRACT.md` limits verbatim; `/1.16` adjustment applies solely to `low_tumor_fraction`, `damaged_archival_dna`, and `limited_clonal_diversity` for max-adjusted regime checks while pooled metrics use raw counts.
3. **Adversarial Edge & Boundary Checks (`verify.py:591-652, 725-819`)**: Tests day `0`, negative days (`-250`), all-NaN report dates, zero depth/affinity, all-`NA` authoritative calls with `POS` `family`/`planned` distractors (requiring `Y == -1`), deterministic tie-breaking, and reversed-order statelessness — every check is explicitly specified by `CONTRACT.md`.
