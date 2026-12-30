# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-169-npjdigitalme-echograph-system-for`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (ARM64 CPU, `bmebench-base-neuro-signal:arm64`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **95 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

- **Seed Spec (`seed_spec.json`)**: `pub_year = 2025` (valid `2025–2026`), venue `npj Digital Medicine`, DOI `10.1038/s41746-025-02140-w`, repo `https://github.com/stanford-aimi/radgraph`, commit `87f11a1ff4d2046a838be5f0243857d93780ddec`.
- **Full-Text Paper Assets**:
  - `authoring/bme-169-npjdigitalme-echograph-system-for/paper.txt`: **39,248 bytes** (`>= 14,000` chars), confirmed full text of *"EchoGraph: A Specialized Solution for Automatic Echocardiography Report Quality Evaluation"* (medRxiv May 8, 2025 preprint corresponding to the published 2025 *npj Digital Medicine* article).
  - `authoring/bme-169-npjdigitalme-echograph-system-for/paper.pdf`: valid PDF 1.6, **14 pages**, 996,357 bytes.
- **Upstream Repo & Provenance Mapping**:
  - `upstream-repo/` exists with exact `HEAD` SHA `87f11a1ff4d2046a838be5f0243857d93780ddec` and origin `https://github.com/stanford-aimi/radgraph`.
  - `PROVENANCE.md` maps concrete paper sections/tables/figures/p. 5 display equations to upstream files (`radgraph/utils.py`, `radgraph/dygie/models/{dygie,ner,entity_beam_pruner,relation}.py`, `radgraph/radgraph.py`, `radgraph/rewards.py`), all verified present on disk.
  - Direct upstream code integration on the critical execution path confirmed:
    - `environment/utils.py`: `echograph_preprocess_report` (as `tokenize`) + `get_entity` from `radgraph/utils.py`.
    - `environment/relation.py`: PyTorch `nn.Module` `RelationExtractor._compute_span_pair_embeddings` and `_compute_relation_scores` directly from `radgraph/dygie/models/relation.py`.
    - `environment/rewards.py`: verbatim `radgraph/rewards.py` extended with the missing measurement-weighted (`w=10` for `MEAS`, `w=1` otherwise) `audit` branch from Figure 2 / p. 5 of the paper.
    - Both Role A and Role B confirmed `standalone-bypass == 0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-visible provenance scan** (`instruction.md`, `environment/**`, `task.toml`; no task-root `README.md`):
  - **0** leaks of paper title, authors (`Chao` et al.), venue (`npj Digital Medicine`), DOI, arXiv/bioRxiv/medRxiv ID, or GitHub/GitLab URLs.
  - `environment/LICENSE` retains only the legally required unmodified MIT license notice (`Copyright (c) 2025 Stanford-AIMI`) without any URL, paper title, author, venue, or DOI.
- **Local/infrastructure/mirror scan** across all of `tasks/bme-169-npjdigitalme-echograph-system-for/`:
  - **0** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering Computation (`T11_BHI`)**: Runs genuine echocardiography clinical entity-relation graph scoring (`RelationExtractor` PyTorch span-pair tensor + mention-score head via `/opt/reader/reader.extract`), clinical text tokenization & graph materialization (`utils.py`, `reader.py`), measurement-weighted multiset clinical fact evaluation (`rewards.py`), and correlated 3-state HMM uncertainty-preserving 16-graph ensemble compression (`RelationExtractor.decode`). Not a stdin/stdout JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins single-threaded BLAS/OMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), performs zero network access, and preserves clean `/opt/reader/` reference modules for tamper-proof verification.
  - Peak RSS measured in Harbor oracle run: **522.81 MiB** (`<= 3072 MiB`), GPU VRAM **0 MiB**, 100% offline deterministic CPU execution.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Non-triviality & Anti-Shortcut**: Compressing the exact correlated 3-state HMM posterior into 16 equally weighted legal document graphs that simultaneously meet all 5 competing objectives (Span, Edge, Fact, Adjacent joint mass pairs, and normalized Packet CDF error) across 12 regimes is a non-convex multi-objective combinatorial discrete-measure approximation problem. `CONTRACT.md` specifies exact mathematical definitions and gates without leaking algorithm recipes.
- **100% Fairness**: Every tested requirement—tokenization, inclusive span indexing, 5 entity labels, 4 relation kinds, `(port, destination)` exclusion across entity/edge types, multiset clinical fact equality (case-folded tokens only, literal units/numbers, weight 10 for `MEAS`), exact HMM log-weight formula, all 5 loss definitions, and all 10 pooled/regime thresholds—is explicitly defined in `instruction.md` and `environment/CONTRACT.md`.
- **Oracle Headroom (`>= 15%` required on all continuous metrics)**:
  - Pooled headroom: Span **63.39%**, Edge **60.07%**, Fact **73.67%**, Adjacent **56.78%**, Packet **19.50%**.
  - Worst-regime headroom: Span **26.16%**, Edge **47.33%**, Fact **68.46%**, Adjacent **41.98%**, Packet **20.85%**.
  - Runtime margin: `3.957 s` vs `560 s` inner / `600 s` outer guard (**141×–151×** margin), zero flaky host-load microbenchmarks.
- **Discrimination Controls (verified from `b-controls/results/` and `b-controls/ctrl5_relation.py`)**:
  - `ctrl1_nop`: **0.0** (`4/174`)
  - `ctrl2_standalone_bypass` (tampered scoring head + 16× greedy MAP): **0.0** (`160/174`, fails integrity + 12/12 regimes)
  - `ctrl3_decoupled` (exact audit + exact HMM marginals + per-sentence Hamilton rounding): **0.0** (`161/174`, fails 12/12 regimes on Adjacent & Packet)
  - `ctrl4_strong_competent` (exact audit + exact HMM + stratified posterior Markov sampling + conditional mode-stratified Hamilton rounding + greedy adjacent 2-swaps): **0.0** (`161/174`, fails 12/12 regimes, pooled Packet `2.6051 > 1.105`)
  - `ctrl5_hamilton_plus_greedy_swap` (verified bug-free exact HMM + exact $P(S)$ mid-quantiles + Hamilton rounding + 6-sweep joint Adjacent+Packet 2-swap local search): **0.0** (`166/174`, fails 7/12 regimes, pooled Packet `1.3080 > 1.105`)
- **Solution Integrity**: `solution/solve.sh` only copies `decoder.py` and appends `audit.py` into `/workspace/{relation.py,rewards.py}`; never reads `/tests/` or cheats.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check (PASS)

### Native Harbor 0.28.0 Receipts (Timestamp-Verified Post-Final-Edit)
- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-169-npjdigitalme-echograph-system-for-oracle/bme-169-npjdigitalme-echograph-s__2RnQfBj`):
  - `verifier/reward.txt` = **`1.0`**
  - `result.json` `exception_info` = `null`, `verifier_result.rewards.reward` = `1.0`
  - `verifier/results.json`: **`174 / 174` passed** across all 17 families (`integrity_and_anti_bypass`, `audit_reward_adversarial`, `structural_legality_and_boundaries`, `R01`..`R12`, `regime_gates`, `pooled_gate`), `elapsed_sec = 3.957`, `max_rss_mib = 522.81`.
  - Artifact timestamp (`10:42:56`) is strictly newer than all `tests/*` (`10:38:08`) and `solution/*` (`10:25:13`).
- **Nop** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-169-npjdigitalme-echograph-system-for-nop/bme-169-npjdigitalme-echograph-s__Qounruh`):
  - `verifier/reward.txt` = **`0.0`**
  - `result.json` `exception_info` = `null`, `verifier_result.rewards.reward` = `0.0`
  - `verifier/results.json`: **`4 / 174` passed** (`170` failed), `elapsed_sec = 1.217`, `max_rss_mib = 514.93`.
  - Artifact timestamp (`10:43:23`) is strictly newer than all task files.

### Ground-Truth Verifier Spot-Checks (`tests/verify.py` & `tests/workloads.py` vs `CONTRACT.md`)
1. **Exact HMM Posterior & Packet Score DP (`compute_exact_packet_law`)**: Verified float64 log-space forward-backward (`alpha`, `beta`, `gamma`, `xi`) and posterior inhomogeneous Markov transition matrix $T_{\text{post}}[i, m, m'] = \exp(L_i[m,m'] + E_{i+1}[m'] + \beta_{i+1}[m'] - \beta_i[m]) = P(z_{i+1}=m' \mid z_i=m)$. The DP convolution `dp_pred = T_post[i-1].T @ dp` followed by `cond_M[m, a]` shift computes exact $P(S = s)$ with asserted total mass tolerance `< 1e-10`. Matches `CONTRACT.md` exactly.
2. **Packet CDF Resolution Loss**: `p_cdf = np.cumsum(P_S)[:T_total]` indexes $k \in \{0, \dots, T-1\}$; `F_floor` computes exact mean distance to $\{0, 1/16, \dots, 1\}$ using `floor`/`ceil` without tie-rounding ambiguity; `A` computes mean $|p_k - q_k|$; `packet_loss = A / (0.00050 + F)`. Matches `CONTRACT.md` exactly.
3. **Clinical Fact Multiset & Structural Legality Spot-Checks**: Verified all 8 adversarial audit unit cases (token-only lowercasing, literal units `55%` vs `55`, bare roots, no partial credit, duplicate-root multiplicity `2 vs 1` / `2 vs 2`, duplicate dependent triple on one root, swapped roots/IDs, `OBS-DP`/`OBS-DA` sensitivity) and all 5 structural boundary cases (including cross-type port collision forcing omission despite `+22` log-weight and exact `[-12, +12]` bounds, `N=16, G=6`, 48-token slashes/periods) directly against `CONTRACT.md` and `validate_contract_packet`. All exact.

---

## 6. Final Verdict

Zero defects found across provenance, anonymity, real-BME-systems authenticity, fairness, baseline discrimination, verifier soundness, and native Harbor 0.28.0 receipts. Approved as **`ready_for_luna`** with score **95 / 100**.
