# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-169-npjdigitalme-echograph-system-for`

**Verdict**: **`ready_for_luna`**
**Audit Score**: **99 / 100** (`0` real defects)
**Theme / Stack**: `T11_BHI` / `neuro-signal` (`linux/arm64`, CPU-only offline)

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (PASS)

- **Publication metadata** ([`seed_spec.json`](file:///data/shared/benchmarks/bme-bench/authoring/bme-169-npjdigitalme-echograph-system-for/seed_spec.json)): `pub_year = 2025` (within `{2025, 2026}`), venue *npj Digital Medicine*, DOI `10.1038/s41746-025-02140-w`, repo `https://github.com/stanford-aimi/radgraph`.
- **Full-text artifacts on disk**:
  - [`paper.pdf`](file:///data/shared/benchmarks/bme-bench/authoring/bme-169-npjdigitalme-echograph-system-for/paper.pdf): Valid PDF 1.6, 14 pages, 996,357 bytes.
  - [`paper.txt`](file:///data/shared/benchmarks/bme-bench/authoring/bme-169-npjdigitalme-echograph-system-for/paper.txt): 39,248 bytes / 38,957 chars (`>= 14,000` chars), containing EchoGraph entity/relation schema (`MEAS`, `ANAT`, `OBS-DP`) and weighted F1 evaluation details.
- **Provenance mapping** ([`PROVENANCE.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-169-npjdigitalme-echograph-system-for/PROVENANCE.md)): Explicitly maps paper sections, figures, tables, and p. 5 display equations to upstream files (`radgraph/utils.py`, `radgraph/dygie/models/relation.py`, `radgraph/radgraph.py`, `radgraph/rewards.py`) and clearly distinguishes synthetic Round 1 service-calibration extensions from published author claims.
- **Upstream repository & AST-verified code integration**:
  - `upstream-repo/` exists on disk with exact `HEAD = 87f11a1ff4d2046a838be5f0243857d93780ddec` matching `seed_spec.json` and `PROVENANCE.md`.
  - Independent AST body verification confirmed exact code equality between starter files in `tasks/.../environment/` and `upstream-repo/radgraph/`:
    - `relation.py::_compute_span_pair_embeddings` == `radgraph/dygie/models/relation.py`
    - `relation.py::_compute_relation_scores` == `radgraph/dygie/models/relation.py`
    - `utils.py::tokenize` == `radgraph/utils.py::echograph_preprocess_report`
    - `rewards.py::{exact_entity_token_match_reward, exact_entity_token_if_rel_exists_reward, exact_entity_token_if_all_match_reward}` == `radgraph/rewards.py`
  - Substantive critical-path execution: clean `/opt/reader/relation.py` (`RelationExtractor.score`) and `/opt/reader/reader.py` (`extract`) generate all edge log-potentials for the hidden streaming regimes; integrity checks enforce byte-identical `utils.py`/`reader.py`, `torch.nn.Module` preservation, `< 1e-12` float64 logit fidelity, and exact legacy reward dispatch (`ctrl2_standalone_bypass` fails with `0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-visible provenance scan** (`instruction.md`, `task.toml`, `environment/**`):
  - Zero occurrences of paper title, authors (`Chao`), venue (`npj Digital Medicine`), DOI (`10.1038`, `10.1101`), PubMed/medRxiv/arXiv/bioRxiv IDs, or GitHub/GitLab URLs (`radgraph`, `echograph`, `dygie`, `github.com`).
  - Only legally required upstream MIT license notice `Copyright (c) 2025 Stanford-AIMI` appears in [`environment/LICENSE`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/environment/LICENSE), which does not leak paper title, authors, venue, repo name, or URL.
- **Local/infrastructure leak scan** (entire `tasks/bme-169-npjdigitalme-echograph-system-for/`):
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Task metadata** ([`task.toml`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/task.toml)): `author_name = "BME-Bench"`, `category = "T11_BHI"`, `difficulty = "hard"`, `gpus = 0`, no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Biomedical systems authenticity**: Authentic echocardiography report structured relation-extraction, EchoGraph measurement-weighted clinical fact audit (`MEAS` weight 10 vs ordinary weight 1, literal units/numbers/laterality, multiset equality), and streaming clinical review queue/escalation calibration built directly atop the upstream PyTorch `RelationExtractor` and report graph pipeline. Not an offline stdin/stdout JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Container & resource compliance** ([`environment/Dockerfile`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/environment/Dockerfile)):
  - Uses authorized `bmebench-base-neuro-signal:arm64`.
  - Retains default `root` user.
  - Pins single-threaded BLAS/OMP/MKL (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and copies clean references to `/opt/reader/`.
  - 100% offline deterministic execution; peak combined RSS `1,098,976 KiB` (`1.05 GiB <= 3.0 GiB` limit); oracle runtime `28.734 s` (`<= 560 s` budget / `600 s` outer timeout, **20.9×** margin).
- **Oracle cleanliness** ([`solution/solve.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/solution/solve.sh), [`solution/decoder.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/solution/decoder.py), [`solution/balance.cpp`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/solution/balance.cpp), [`solution/audit.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/solution/audit.py)): Clean local C++/Python implementation using only supplied inputs and workspace modules; zero access to `/tests/` or `/opt/reader/`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **No shortcut / no recipe leak**: Coupled multi-batch, multi-objective 16-row ensemble quantization under stateful mode feedback (`q`, `h`, `U`, `S`) is neither self-fuzzable nor convex/KKT-certifiable. [`CONTRACT.md`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/environment/CONTRACT.md) specifies exact interfaces, state equations, and loss formulas without revealing any optimization algorithm.
- **100% fairness & oracle headroom**: Every tested invariant, tokenization rule, span/edge key space, state transition, metric formula, and pooled/per-regime ceiling is explicitly specified in `CONTRACT.md`. All 30 continuous SLAs exhibit **`>= 17.9%`** fair oracle headroom (tightest: pooled `Prefix` `+17.9%`, pooled `Escalation` `+19.5%`; widest: `+46.9%`). Zero host-load microbenchmarks.
- **Verified discrimination matrix** ([`B-REPORT.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-169-npjdigitalme-echograph-system-for/B-REPORT.md) + `b-controls/results/*.json`):
  - `ctrl1_nop`: `reward = 0.0` (8/35 passed)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (2/3 passed; failed `torch.nn.Module` integrity)
  - `ctrl3_decoupled_marginal`: `reward = 0.0` (39/64 passed; failed 5 families)
  - `ctrl4_strong_competent_baseline` (exact-`P` sequential per-field coupled greedy + swap): `reward = 0.0` (54/64 passed; failed `Prefix = 2.0011 > 1.215` and `Escalation = 1.8499 > 1.230` across all 4 regimes + pooled)
  - `ctrl5_r0_winner` (archived Round 0 winning strategy): `reward = 0.0` (34/64 passed; failed all 6 axes across all 4 regimes + pooled)
  - `ctrl6_strong_batch_joint_coord` (exact-`P` full-batch 16×5 joint coordinate descent across all 6 losses): `reward = 0.0` (49/64 passed; failed `Annotation = 0.0460 > 0.0370`, `Prefix = 1.3908 > 1.215`, `Escalation = 1.2750 > 1.230` across all 4 regimes + pooled)
- **Minor non-blocking observation**: [`instruction.md`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/instruction.md#L7) says "five simultaneous accuracy requirements" while `CONTRACT.md` authoritatively numbers and tabulates all six losses (`Annotation`, `Fact`, `Flow`, `Diversion`, `Prefix`, `Escalation`). Because `instruction.md` explicitly delegates the full specification to `CONTRACT.md`, this causes zero ambiguity or unfairness.

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle** (`bme-169-npjdigitalme-echograph-system-for-oracle/bme-169-npjdigitalme-echograph-s__Ar7qMMw`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `n_errored_trials: 0`
  - `verifier/results.json`: `64/64` passed across all 8 hidden families (`integrity_and_upstream_preservation`, `audit_standalone_and_materialized`, `boundary_and_edge_cases`, 4 independent 68-stream clinical regimes, and `pooled_sla_and_resources`); `elapsed_sec = 28.734 s`; `total_rss_kib = 1,098,976 KiB`.
- **Nop** (`bme-169-npjdigitalme-echograph-system-for-nop/bme-169-npjdigitalme-echograph-s__AgxV9Do`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `n_errored_trials: 0`
  - `verifier/results.json`: `8/35` passed (integrity & resource guards pass; all audit, boundary, and streaming regime families fail cleanly on `NotImplementedError`); `elapsed_sec = 3.157 s`.

---

## 6. Independent Ground-Truth Spot-Check of Hidden Assertions (PASS)

1. **Audit multiset equality & `MEAS` weighting on ordinary roots** ([`tests/engine.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/engine.py#L36-L78), [`tests/scenarios.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/scenarios.py#L645-L802)): Verified canonical sorted-tuple multiset representation of direct dependents `(tok.lower(), label, kind)`, weight 10 whenever either root or any attached dependent has `label == "MEAS"`, literal numeric/unit comparison, and `min(c_hyp, c_ref)` intersection matching `CONTRACT.md` exactly.
2. **Exact forward target law `P` & state transitions** ([`tests/engine.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/engine.py#L310-L459)): Verified base mode logits (`initial` at stream start, `bridge + initial` at later batch starts, `links[i-1]` within batch), pre-service `(q/5)*pressure + (h/3)*escalation` tilt, post-service queue/diversion/escalation update (`w = 2*(d//10) + d%10`, `v = max(0, q-cap)+w`, `e = max(0, v-5)`, `h' = 3 if e>0 else max(0, h-1)`), and algebraic exactness of separate `post_U[z,q,h,U]` and `post_S[z,q,h,S]` marginal propagation.
3. **Six-axis loss computation** ([`tests/engine.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/engine.py#L462-L579)): Verified distinct span/edge key spaces with `/(2G)` normalization for `Annotation`, `weight(k)*D(k)^2/B` for `Fact`, pre-field `(q,h,M)` for `Flow`, post-field `(q',U')` for `Diversion`, `T`-entry `Prefix` CDF, and unconditioned `2*(T+1)`-entry joint `Escalation` CDF with exact finite-resolution denominator `0.00050 + mean(min_j |p - j/16|)`.
