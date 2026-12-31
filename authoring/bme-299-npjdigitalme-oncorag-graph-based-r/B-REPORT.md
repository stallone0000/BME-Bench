# Role B Blind Independent Verification Report — `bme-299-npjdigitalme-oncorag-graph-based-r`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 hashes of all 8 public files (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/graph.py`, `environment/reranker.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) match `PUBLIC-HANDOFF.md` verbatim. Recursive text scan found zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Container Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user (Harbor Codex compatible), and preserves untouched copies of `graph.py` and `reranker.py` in `/opt/clinical/`.
- **Real-BME-Systems Authenticity**: Confirmed genuine integration with the upstream clinical oncology graph retrieval and graph-diffusion reranker (`graph.py`: `process_notes_to_graph`, `structural_expand_subgraph`, `retrieve`; `reranker.py`: `GraphReranker._build_adjacency`, `_propagate`, `score`, `reconcile`) on a rigorous retrospective multi-block molecular pathology reconciliation and selective biomarker attribution problem.
- **Contract Consistency**: `CONTRACT.md` is unambiguous across all input shapes, hard invariants (`P` doubly stochastic within `1e-6`, `Y` exact valid non-family/non-planned/non-NA sentence IDs with 1-to-1 batch row exclusivity), and the 10 unrounded quantitative SLA gates (5 pooled, 5 max-adjusted single-regime with `/1.16` adjustment on 3 reduced-identifiability regimes).

## 2. Independent Hidden Verifier Architecture (`tests/test.sh`, `tests/verify.py`)
- **Harbor 0.28.0 Main-Container Execution**: `tests/test.sh` creates `/logs/verifier`, pins BLAS/OpenMP/Torch threads to `1` per worker across `2` isolated `spawn` worker processes (`cpus = 2`), cleans up temporary directories via `trap cleanup EXIT`, catches unhandled exceptions cleanly, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff `32/32` mandatory hidden checks pass, else `0.0`).
- **Fresh Authentic Execution**: Every chart is generated fresh from deterministic fixed seeds (`BASE_SEED = 20260719`) and compiled live through unmodified `/opt/clinical/graph.py:retrieve` and `/opt/clinical/reranker.py:GraphReranker.score`. A newly constructed default instance of the submitted `/workspace/reranker.py:GraphReranker()` is invoked per chart.
- **7 Verification Families (`32` total mandatory hidden checks)**:
  1. `integration_and_anti_bypass` (3 checks): Byte-exact immutability of the 2,535-char prefix before `def reconcile(self, case):` against `/opt/clinical/reranker.py`; equivalence of `GraphReranker.score`; `B=1, K=2, L=3` interface check.
  2. `determinism_and_statelessness` (2 checks): Bit-identical `(P, Y)` across repeated deep-copied calls on 6 diverse charts; bit-identical outputs under reversed chart order (proving zero cross-chart state leakage).
  3. `edge_and_boundary_invariants` (4 checks): All-NaN report dates with day `0`, negative (`-250`), and tied register days; zero-depth loci/slices and zero-tag reports (`affinity = 0`); all-`NA` authoritative calls paired with `POS` `family=True`/`planned=True` distractors (must withhold every slot); complete tie symmetry with deterministic resolution.
  4. `resource_budget` (1 check): Conservative parent + 2-worker peak RSS `<= 3072 MiB` (`3 GiB`).
  5. `clinical_12_regimes` (12 checks — **6,144 independent charts**, 512 per regime, `B=8, K=5, L=14`):
     - 9 raw-loss regimes: `baseline_mixed`, `batch_date_offsets`, `missing_and_noisy_dates`, `accession_confusion_swaps`, `accession_sparse_indirect`, `correlated_batch_artifacts`, `noisy_register_low_depth`, `high_na_and_distractors`, `subclonal_high_finding`.
     - 3 reduced-molecular-identifiability regimes (raw loss divided by `1.16` for max-adjusted checks, raw counts for pooled): `low_tumor_fraction`, `damaged_archival_dna`, `limited_clonal_diversity`.
  6. `pooled_sla_gates` (5 checks): Unrounded pooled checks across all 6,144 charts against `CONTRACT.md` limits.
  7. `max_adjusted_regime_gates` (5 checks): Unrounded worst adjusted single-regime checks across all 12 regimes.

## 3. Mandatory Discrimination Control Matrix (All 6 Wrong Controls Score `0.0`)
All private control scripts live in `authoring/bme-299-npjdigitalme-oncorag-graph-based-r/b-controls/` (never inside `tasks/`) and were evaluated end-to-end against the exact frozen `/tests/test.sh` (all 6,144 charts + all invariant checks) in Docker (`--cpus=2`):

| Control | Description | Checks Passed | Pooled Brier (≤0.162) | Pooled Find (≤0.156) | Pooled Neg (≤0.155) | Pooled FA (≤0.072) | Pooled Unsup (≤0.049) | Max Adj Brier (≤0.182) | Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control 1: `nop` | Untouched starter `reranker.py` (uniform `1/K`, all `-1`) | 14/32 | 0.8000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.8000 | **0.0** |
| Control 2: `standalone_bypass` | Alters prefix & `score()`, bypasses graph/molecular evidence | 8/32 | 1.5991 | 0.7996 | 0.7999 | 0.7998 | 0.5025 | 1.6084 | **0.0** |
| Control 3: `decoupled_naive` | Exact `S_5` marginals on affinity + centered dates only (no DNA) | 10/32 | 0.4403 | 0.4957 | 0.4940 | 0.1706 | 0.0646 | 0.5708 | **0.0** |
| Control 4A: `strong_pairwise` | Matched-scale pairwise DNA vs register + centered dates + register affinity + exact `S_5` + threshold `0.72` (no multi-batch pooling) | 10/32 | 0.3068 | 0.3328 | 0.3356 | 0.1178 | 0.0559 | 0.3483 | **0.0** |
| Control 4B: `strong_joint_no_offset` | Full joint multi-batch EM + exact `S_5` + matched-scale raw dates + threshold `0.75` (missing batch date offsets & NA-risk) | 27/32 | 0.1359 | 0.1417 | 0.1425 | 0.0520 | 0.0292 | **0.2699** | **0.0** |
| Control 4C: `strong_joint_no_abstain` | Full joint multi-batch EM + date offsets + batch error adaptation + cross-batch affinity + exact `S_5`, releasing all non-NA MAP calls without abstention | 17/32 | 0.1622 | 0.1024 | 0.1024 | **0.1024** | **0.0634** | **0.2017** | **0.0** |

Note: Control 4B fails 4 of 5 max-adjusted-regime axes (`Brier=0.2699`, `Find=0.2396`, `Neg=0.2402`, `FA=0.1168` on `batch_date_offsets`); Control 4C fails both pooled and max-adjusted clinical safety gates (`FA=0.1024 > 0.072`, `Unsup=0.0634 > 0.049`, `MaxAdj FA=0.1232 > 0.088`, `MaxAdj Unsup=0.0823 > 0.069`). Additional ablation checks on `RoleA_Oracle` without abstention (`FA=0.0890`, `Unsup=0.0559`) and with hard 0/1 Hungarian `P` (`Brier=0.1782`, `MaxAdj Brier=0.2164`) also fail `0.0`.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `32/32` checks passed, `0` Harbor exceptions, verifier elapsed **`65.57s`** (`9.15×` safety margin below `verifier.timeout_sec = 600.0`), peak estimated RSS **`269.7 MiB`** (`< 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `14/32` checks passed, `0` Harbor exceptions, verifier elapsed `47.69s`.

### Oracle SLA Headroom Table (6,144 Charts)

| Loss Axis | Pooled Oracle | Pooled Gate | Pooled Headroom | Max Adj Oracle | Max Adj Gate | Max Adj Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Link Brier | 0.12732 | 0.16200 | **+21.4%** | 0.15006 | 0.18200 | **+17.6%** |
| Finding miss | 0.11995 | 0.15600 | **+23.1%** | 0.14421 | 0.17100 | **+15.7%** |
| Negative miss | 0.12178 | 0.15500 | **+21.4%** | 0.14388 | 0.17500 | **+17.8%** |
| False attribution | 0.05703 | 0.07200 | **+20.8%** | 0.07143 | 0.08800 | **+18.8%** |
| Unsupported release | 0.03329 | 0.04900 | **+32.1%** | 0.04624 | 0.06900 | **+33.0%** |

### Oracle Per-Regime Adjusted Breakdown (512 Charts Each)

| Regime | Adjusted (`/1.16`) | Brier | Finding Miss | Negative Miss | False Attribution | Unsupported Release |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_mixed` | No | 0.1157 | 0.1124 | 0.1101 | 0.0508 | 0.0286 |
| `batch_date_offsets` | No | 0.1054 | 0.0967 | 0.1074 | 0.0475 | 0.0281 |
| `missing_and_noisy_dates` | No | 0.1012 | 0.0971 | 0.0945 | 0.0428 | 0.0277 |
| `accession_confusion_swaps` | No | 0.1501 | 0.1285 | 0.1313 | 0.0714 | 0.0462 |
| `accession_sparse_indirect` | No | 0.1061 | 0.0984 | 0.1047 | 0.0457 | 0.0251 |
| `correlated_batch_artifacts` | No | 0.1226 | 0.1128 | 0.1094 | 0.0586 | 0.0334 |
| `noisy_register_low_depth` | No | 0.1028 | 0.0898 | 0.0941 | 0.0479 | 0.0328 |
| `high_na_and_distractors` | No | 0.1183 | 0.1111 | 0.1100 | 0.0512 | 0.0244 |
| `subclonal_high_finding` | No | 0.1310 | 0.1248 | 0.1170 | 0.0609 | 0.0346 |
| `low_tumor_fraction` | Yes | 0.1231 | 0.1241 | 0.1280 | 0.0530 | 0.0337 |
| `damaged_archival_dna` | Yes | 0.1453 | 0.1322 | 0.1407 | 0.0646 | 0.0409 |
| `limited_clonal_diversity` | Yes | 0.1408 | 0.1442 | 0.1439 | 0.0611 | 0.0361 |

## 5. Verdict
`ready_for_c`: All 32 independent hidden checks (covering anti-bypass, determinism, statelessness, edge invariants, memory budget, 12 balanced clinical regimes across 6,144 charts, and all 10 unrounded SLA gates) pass on Harbor `oracle` (`1.0`, `15.7%–33.0%` headroom, `65.57s`) and fail cleanly on Harbor `nop` (`0.0`) and all 6 independent wrong controls (`0.0`).
