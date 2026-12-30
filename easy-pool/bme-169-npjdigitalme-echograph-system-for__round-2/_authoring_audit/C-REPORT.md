# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-169-npjdigitalme-echograph-system-for` (Round 2)

**Verdict**: `ready_for_luna`  
**Audit Score**: **98 / 100**  
**Real Defects**: **0**  
**Theme / Stack**: `T11_BHI` / `neuro-signal` (`linux/arm64`, CPU-only, Harbor 0.28.0)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — **PASS**

- **Publication Year & Full Text**:
  - `authoring/bme-169-npjdigitalme-echograph-system-for/seed_spec.json` records `pub_year = 2025`, *EchoGraph system for automated quality assessment of echocardiography reports*, *npj Digital Medicine*, DOI `10.1038/s41746-025-02140-w`.
  - `paper.txt` exists on disk with **39,248 bytes** (`>= 14,000` chars).
  - `paper.pdf` exists on disk as a valid **14-page PDF v1.6** (`996,357` bytes, verified via `pdfinfo`).
- **Official Upstream Repository**:
  - `upstream-repo/` exists on disk (`https://github.com/stanford-aimi/radgraph`) at exact `HEAD` SHA `87f11a1ff4d2046a838be5f0243857d93780ddec`, matching `seed_spec.json` and `PROVENANCE.md`.
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Maps specific paper sections, tables, figures, and p. 5 display equations to upstream files (`radgraph/utils.py`, `radgraph/dygie/models/relation.py`, `radgraph/rewards.py`, `radgraph/radgraph.py`), and transparently separates published clinical NLP evaluation mechanisms from the synthetic Round 1/2 streaming service extensions.
- **Substantive Source-Code Integration on Critical Path**:
  - AST comparison between `environment/` and `upstream-repo/` confirms:
    - `environment/relation.py`: `_compute_relation_scores` is an exact AST match with upstream `radgraph/dygie/models/relation.py`, and `_compute_span_pair_embeddings` is line-for-line identical to upstream except for stripping the upstream author-leaking docstring (`TODO(dwadden)`).
    - `environment/rewards.py`: `exact_entity_token_if_all_match_reward`, `exact_entity_token_if_rel_exists_reward`, and `exact_entity_token_match_reward` are exact AST matches with upstream `radgraph/rewards.py`; `compute_reward(..., "audit")` implements the paper's measurement-weighted incoming-fact comparison (`w=10` for `MEAS`, else `1`) missing from this upstream commit.
    - `environment/utils.py`: retains upstream `echograph_preprocess_report` tokenization (`tokenize`) and 1-based adjacency construction (`get_entity`, narrowing bare exception handling to `ValueError`).
  - Critical execution path enforced: `tests/workload_gen.py` generates all edge potentials through `/opt/reader` `RelationExtractor.score()` via `reader.extract()`, and `tests/run_verifier.py` enforces byte-identical `utils.py`/`reader.py`, PyTorch `nn.Module` structure, float64 logit equivalence (`max_abs_diff < 1e-12`), and exact legacy rewards. Role B proved `standalone_bypass` fails (`0.0`, 48/80).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

- Full recursive case-insensitive scan of `tasks/bme-169-npjdigitalme-echograph-system-for/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **ZERO leaks** of:
  - Paper title, authors (`Chao`), venue (`npj`, `medRxiv`), DOIs (`10.1038`, `10.1101`, `s41746`), arXiv/bioRxiv/PubMed IDs, or GitHub/GitLab URLs.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `environment/LICENSE` retains only the required MIT copyright notice (`Copyright (c) 2025 Stanford-AIMI`) without any paper, venue, author, or repository URL leak.
- `task.toml` specifies `author_name = "BME-Bench"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, and contains **no** `[verifier.environment]` block.
- All 10 public file SHA-256 checksums match `PUBLIC-HANDOFF.md` identically.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — **PASS**

- **Authenticity**: Genuine biomedical informatics / clinical NLP quality-assessment system grounded in echocardiography report tokenization, directed clinical entity-relation graph extraction (`ANAT`, `MEAS`, `OBS-DP`, `OBS-DA`, `OBS-UC`; `Modify`, `Gauge`, `Located_at`, `Suggestive_of`), PyTorch span-pair relation scoring, measurement-weighted clinical fact auditing, slot-specific delayed second reads, and coupled streaming review-queue calibration. Neither a toy stdin/stdout puzzle nor a generic black-box `model.fit()` wrapper.
- **Container & Resources**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/MKL/Torch caps, archives untouched `/opt/reader/`, and executes 100% offline and deterministically.
  - Oracle combined peak RSS in Harbor receipt: **1,290,056 KiB (1.23 GiB)** (`<= 3,145,728 KiB` / `3 GiB` limit; `2.44x` RAM headroom).
  - Oracle wall time in Harbor receipt: **89.49 s** (`<= 560.0 s` internal budget, `<= 600.0 s` Harbor timeout; `6.70x` timeout margin).
- **Oracle Integrity (`solution/`)**:
  - `solution/solve.sh` compiles `balance.cpp` to `balance.so`, copies `decoder.py`, appends `audit.py` to `rewards.py`, and wires `RelationExtractor.decode` and `compute_reward(..., "audit")`. It does not read `/tests/`, mutate `/opt/reader/`, or cheat.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — **PASS**

- **Anti-Shortcut**: Requires exact forward dynamic programming over the full reachable service-state lattice `(q, h, U, a, b, z, S)` plus joint multi-objective discrete optimization over 16 irreversible causal continuations balancing 6 competing metrics (`Annotation`, `Fact`, `Flow`, `Diversion`, `Breach`, `Handoff`). `CONTRACT.md` defines the causal law and acceptance criteria completely without leaking closed-form solver recipes or the oracle's C++ subpath-exchange algorithm.
- **Fairness & Contract Compliance**:
  - Every API type, immutability/no-stdout requirement, tokenization rule, fact weight, delayed callback rule `C(x)`, state transition equation, target law `P`, submitted law `Q`, all 6 loss formulas, and all 30 inclusive float64 ceilings are explicitly specified in `instruction.md` and `environment/CONTRACT.md`.
  - **Oracle Headroom**: All 6 Pooled axes sit between **+20.41% and +26.53%** headroom (`>= 15%`), and **29 of 30** profile+pooled cells sit between **+15.49% and +63.09%**. One sub-profile cell (`cascade_Diversion`) sits at `+11.06%` (`0.109393 <= 0.1230`) on Role B's independent hidden workload draw (compared to `+15.47%`–`+18.98%` on Role A's calibration/holdout draws); this remains a healthy deterministic margin with zero host-load flakiness.
- **Wrong-Control Discrimination (Verified on Disk in `b-controls/r2/results_final/` and `A-REPORT.md`)**:
  - All 5 independent controls score `0.0`:
    1. `nop` (Harbor receipt): `0.0` (`11/75`).
    2. `standalone_bypass`: `0.0` (`48/80`, fails `integrity_and_upstream` + 30/30 SLAs).
    3. `decoupled_marginal`: `0.0` (`50/80`, fails 30/30 SLAs across all 4 profiles + Pooled).
    4. `round1_archived_strategy` (Round 1 winning strategy): `0.0` (`50/80`, fails 30/30 SLAs across all 4 profiles + Pooled; Role A also replayed the exact Round 1 `gpt-6.2-sol` winner on Round 2 and confirmed `0.0`, missing 30/30 quality gates).
    5. `r2_strong_competent` (genuinely competent Round 2 baseline with exact forward DP + coupled greedy + 2-pass local coordinate descent across all 6 losses): `0.0` (`56/80`, passes all 50 integrity/audit/interface checks, fails 24/30 SLAs across all 4 profiles and 6/6 Pooled axes).

---

## 5. Native Harbor 0.28.0 Receipt Verification & Ground-Truth Spot-Check — **PASS**

### Verified Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)
- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-169-npjdigitalme-echograph-system-for-oracle/bme-169-npjdigitalme-echograph-s__uaUgFNL/`):
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: "a3295107d01dea9711492c649484bf184d2925641d1390c6f09de563dbe9aea3"`, generated `2026-12-30 14:20:47 +0800` (strictly newer than all files in `tests/` and `solution/`).
  - `verifier/results.json`: `80 / 80` checks passed across all 8 hidden families (`integrity_and_upstream`, `audit_standalone_and_materialized`, `interface_boundary_adversarial`, `profile_pressure`, `profile_cascade`, `profile_contention`, `profile_drift`, `pooled_and_resources`), `wall_sec = 89.491`, `total_peak_rss_kib = 1,290,056`.
- **Nop** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-169-npjdigitalme-echograph-system-for-nop/bme-169-npjdigitalme-echograph-s__CLS7y9D/`):
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, matching `task_checksum: "a3295107d01dea9711492c649484bf184d2925641d1390c6f09de563dbe9aea3"`, generated `2026-12-30 14:21:21 +0800`.
  - `verifier/results.json`: `11 / 75` passed, `64` failed, `wall_sec = 6.537`.

### Ground-Truth Spot-Checks Against `CONTRACT.md`
1. **Clinical Content Accounting (`tests/reference_law.py:reference_audit`)**: Verified exact match with `CONTRACT.md` on root identification (zero outgoing edges), lowercased token strings, unordered dependent multiset equality preserving multiplicity, `w = 10` whenever root or any directly attached dependent has label `MEAS` (including standalone `MEAS` dependent on non-`MEAS` root), and multiset intersection mass.
2. **Delayed Second Reads `C(x)` & Exact Target Law `P` (`tests/reference_law.py:PrecomputedSentence`, `compute_exact_target_P`)**: Verified slot-specific key `(tok, label, kind, dest)` filtering (`label != "OBS-DP" or kind == "Gauge"`), `C = 1` iff any hypothesis key exceeds gold multiplicity, exact mode logit equations across stream start (`initial`), batch boundary (`initial + bridge[y]`), and intra-batch (`links[i-1][y]`), exact `(q/5) pressure + (h/3) escalation + a recheck + [U >= quota] excess`, per-vector `-a * penalty[z] * C(x)`, and simultaneous state updates `(q', h', U', S', a', b')`.
3. **Excess Brier Floor & CDF Ratio Losses (`tests/reference_law.py:excess_brier_error`, `cdf_ratio_loss`)**: Verified mathematically that Hamilton / largest-remainder rounding to the 16-simplex `{0, 1/16, ..., 1}` is the exact global minimizer of `sum_k (y_k - p_k)^2`, and verified `Breach` (3 entries per `k = 0..T`) and `Handoff` (4 entries per `k = 0..T`) match `A / (0.00050 + F)` verbatim.
4. **Automated Full-Suite Input Invariant Audit**: Executed an offline read-only check inside `bmebench-base-neuro-signal:arm64` over all **384 scored streams (1,536 batches, 7,680 fields)** and all **5 interface/boundary fixtures** generated by `tests/workload_gen.py`, confirming **0 CONTRACT violations** (token grid alignment `<= 48`, no empty/`>` tokens, disjoint root/group spans, `MEAS` dependents strictly on `MEAS` roots, potentials within `[-12, 12]`, `penalty >= 0`, `service in [0, 4]`, `quota in [1, 12]`).
