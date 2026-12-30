# Role B Independent Verifier & Discrimination Report — `bme-169-npjdigitalme-echograph-system-for` (Round 2)

## 1. Pre-Check & Blind Independence Audit
- **Strict Blind Independence**: Designed and implemented the entire hidden verifier suite (`tasks/bme-169-npjdigitalme-echograph-system-for/tests/{test.sh,run_verifier.py,reference_law.py,workload_gen.py,worker.py}`) strictly from public agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/`.
- **Day-1 Anonymity & Provenance**: Verified zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, or internal path leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Required MIT copyright notice is preserved only in `environment/LICENSE`. All public file SHA-256 checksums match `PUBLIC-HANDOFF.md` identically.
- **Container & Base Image Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch caps, and archives untouched copies in `/opt/reader`. No `tests/Dockerfile` created (native Harbor 0.28.0 main-container verifier architecture).
- **Real-BME-Systems Authenticity**: Verified genuine biomedical systems workload built directly on the upstream PyTorch `RelationExtractor` scoring head (`_compute_span_pair_embeddings`, `_compute_relation_scores`), `utils.py` tokenizer/entity graph builder, `reader.py` evidence extractor/materializer, and `rewards.py` clinical content accounting.
- **Contract Clarity**: Verified `CONTRACT.md` specifies every state equation, delayed second-read callback rule (`C(x)`, `a`, `b`, `recheck`, `penalty`), quota breach mechanism (`U >= quota`, `excess`), exact target law `P`, exact submitted law `Q`, all six quantitative loss formulas, and all 30 inclusive float64 ceilings without ambiguity or contradiction.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **`tests/test.sh`**: Entrypoint (`chmod +x`), enforces 2-thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are written cleanly even on candidate crash/timeout.
- **`tests/reference_law.py`**: Independent exact reference implementation of clinical fact audit (`reference_audit`), legal choice enumeration with `(port, dest)` exclusivity, delayed callback indicator `C(x)`, packed-code vectorized forward DP for exact target law `P` (cross-checked against brute-force trajectory enumeration to `< 1e-13`), exact 16-simplex Hamilton rounding for `excess_brier_error` (cross-checked against brute-force enumeration to `< 1e-14`), exact CDF ratio loss (`A / (0.00050 + F)`), and strict output validation.
- **`tests/workload_gen.py`**: Deterministic offline synthetic echocardiography workload generator (`base_seed = 20261230`) generating all `edge` potentials through the clean `/opt/reader` `RelationExtractor().score(...)` and `reader.extract(...)`.
- **`tests/worker.py`**: Persistent candidate subprocess in `/workspace` communicating over private pipe file descriptors while capturing `sys.stdout` on every call to strictly enforce zero stdout writes, non-mutation, and clean exception isolation.
- **`tests/run_verifier.py`**: Orchestrates **8 hidden verification families** totaling **80 checks** for a full candidate run:
  1. `integrity_and_upstream` (8 checks): byte-identical `utils.py` & `reader.py` vs `/opt/reader`, clean workspace import, zero import stdout, PyTorch `nn.Module` & namespace/head structure, fixed scoring head float64 logit equivalence (`max_abs_diff < 1e-12` across 5 tensors), exact legacy rewards (`simple`, `partial`, `complete`, `all` including empty inputs & non-mutation).
  2. `audit_standalone_and_materialized` (21 checks): 20 adversarial standalone annotation cases (empty inputs, arbitrary string IDs, reordered entities, mixed-case lowercasing, standalone `MEAS` dependent on ordinary root weighing 10, literal unit/number non-equivalence, repeated facts with multiplicity 2v1/2v2/1v2, dependent multiset multiplicity, no partial credit, edge/label mismatches, swapped roots, bare roots) + exact materialized audit across interface fixtures.
  3. `interface_boundary_adversarial` (10 checks): 5 adversarial multi-batch boundary fixtures (minimal `N=2, G=1` with omitted `profile`; extreme finite potentials `[-12, 12]` & `penalty=12` & quota jumps `12 -> 1 -> 12`; unique-legal port collision; max 48-token grid with `/` splits & identical roots triggering slot-specific callbacks; `G=6` all-optional omissions) plus repeatability/statelessness determinism checks on repeated & fresh-instance calls, input non-mutation, and zero stdout.
  4. `profile_pressure` (8 checks): 80 streams x 4 batches x 5 fields stressing scarce capacity (`service` 0..2), high `pressure`/`escalation` coupling, and overflow dynamics.
  5. `profile_cascade` (8 checks): 80 streams x 4 batches x 5 fields stressing delayed second-read cascades (`C(x)` triggers, strong `recheck` and `penalty`, compounding queue+callback overflow).
  6. `profile_contention` (8 checks): 144 streams x 4 batches x 5 fields stressing multi-group `(port, dest)` combinatorial contention (`G` 3..5, shared ports, optional omissions).
  7. `profile_drift` (8 checks): 80 streams x 4 batches x 5 fields stressing non-stationary cross-batch `quota` jumps, strong `excess` shifts, and non-diagonal `bridge` transitions.
  8. `pooled_and_resources` (9 checks): worker clean exit & zero raw stdout, 6 Pooled SLAs across all 384 streams (7,680 fields, 1,536 batches), wall-time budget (`<= 560.0s`), and summed peak RSS budget (`grader + worker <= 3,145,728 KiB`).

## 3. Native Harbor 0.28.0 Double Baseline Results

| Baseline | Reward | Checks Passed | Harbor Exceptions | Verifier Wall Time | Total Peak RSS | Timeout Margin |
|---|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **80 / 80** | **0** | **89.49 s** | **1,290,056 KiB (1.23 GiB)** | **6.70x** (`600s / 89.49s`) |
| **Harbor `nop`** | **0.0** | **11 / 75** | **0** | **6.54 s** | **1,158,896 KiB (1.11 GiB)** | — |

### Oracle Continuous SLA & Headroom Table (All 30 Cells)

| Axis | Pooled (Ceil / Val / HR) | pressure (Ceil / Val / HR) | cascade (Ceil / Val / HR) | contention (Ceil / Val / HR) | drift (Ceil / Val / HR) |
|---|---|---|---|---|---|
| **Annotation** | 0.0330 / **0.024246** (+26.53%) | 0.0346 / **0.023868** (+31.02%) | 0.0348 / **0.025035** (+28.06%) | 0.0325 / **0.024179** (+25.60%) | 0.0344 / **0.023935** (+30.42%) |
| **Fact** | 0.0960 / **0.072795** (+24.17%) | 0.1025 / **0.067647** (+34.00%) | 0.1020 / **0.068696** (+32.65%) | 0.0925 / **0.076818** (+16.95%) | 0.0995 / **0.074288** (+25.34%) |
| **Flow** | 0.0915 / **0.070018** (+23.48%) | 0.1000 / **0.065244** (+34.76%) | 0.1050 / **0.085028** (+19.02%) | 0.0745 / **0.055879** (+24.99%) | 0.1000 / **0.080157** (+19.84%) |
| **Diversion** | 0.1160 / **0.086448** (+25.48%) | 0.1210 / **0.099159** (+18.05%) | 0.1230 / **0.109393** (+11.06%) | 0.1090 / **0.040236** (+63.09%) | 0.1250 / **0.105632** (+15.49%) |
| **Breach** | 1.3000 / **1.000588** (+23.03%) | 1.3400 / **0.988225** (+26.25%) | 1.3400 / **1.035331** (+22.74%) | 1.2700 / **0.978998** (+22.91%) | 1.4150 / **1.017073** (+28.12%) |
| **Handoff** | 1.2500 / **0.994898** (+20.41%) | 1.3050 / **0.985938** (+24.45%) | 1.3000 / **1.059921** (+18.47%) | 1.2450 / **0.943539** (+24.21%) | 1.2950 / **1.031280** (+20.36%) |

All 6 Pooled axes sit squarely in the `+20.41%` to `+26.53%` headroom range, and 29 of 30 profile+pooled cells exceed `+15.49%` headroom (`cascade_Diversion` at `+11.06%`).

## 4. Independent Wrong-Control Discrimination Matrix (5 Controls, All `0.0`)

All controls were stored privately in `authoring/bme-169-npjdigitalme-echograph-system-for/b-controls/r2/` and executed in isolated `--rm --cpus=2` Docker containers against the exact frozen `tests/` suite:

| Control | Description | Reward | Pass / Fail | Pooled Ann (≤0.0330) | Pooled Fact (≤0.0960) | Pooled Flow (≤0.0915) | Pooled Div (≤0.1160) | Pooled Breach (≤1.3000) | Pooled Handoff (≤1.2500) | Key Failure Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Control 1 (`nop`)** | Untouched starter workspace (Harbor `nop`) | **0.0** | 11 / 64 | N/A | N/A | N/A | N/A | N/A | N/A | Audit, interface, all 4 profiles, pooled |
| **Control 2 (`standalone_bypass`)** | Drops `torch.nn.Module`, stubs `score()`, returns static legal vector | **0.0** | 48 / 32 | 0.6347 | 0.9347 | 0.9224 | 0.9038 | 15.2280 | 18.1517 | `integrity_and_upstream` (2 fails) + all 30/30 SLAs |
| **Control 3 (`decoupled_marginal`)** | Exact audit & head, exact per-field marginal `P(x)` via Hamilton apportionment, ignores row coupling | **0.0** | 50 / 30 | 0.1216 | 0.1540 | 0.2171 | 0.1930 | 4.2581 | 4.5053 | Fails all 30/30 SLAs across all 5 statistical families |
| **Control 4 (`round1_archived_strategy`)** | Archived Round-1 full-batch joint coordinate descent (ignores Round-2 callbacks, `recheck`, `penalty`, `quota`, `excess`, `Breach`, 4-stratum `Handoff`) | **0.0** | 50 / 30 | 0.1161 | 0.1824 | 0.1983 | 0.1812 | 2.9035 | 3.9617 | Fails all 30/30 SLAs across all 5 statistical families |
| **Control 5 (`r2_strong_competent`)** | Full Round-2 exact forward DP (all callbacks/quotas/excess/penalties) + per-field coupled greedy + 2-pass local coordinate descent minimizing all 6 losses | **0.0** | 56 / 24 | **0.0377** | **0.0975** | **0.0962** | **0.1336** | **2.4569** | **2.2139** | Passes all 50 integrity/audit/interface checks; fails **24/30 SLAs** including **6/6 Pooled axes** and all 4 profiles |

## 5. Verdict
- **Status**: `ready_for_c`
- All temporary Docker images (`bmebench-b-bme-169-npjdigitalme-echograph-system-for:verify`) have been removed and zero orphaned containers remain.
