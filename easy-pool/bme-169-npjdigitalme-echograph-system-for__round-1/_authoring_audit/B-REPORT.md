# Role B Blind Independent Verifier Report — `bme-169-npjdigitalme-echograph-system-for` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited prior to designing and freezing the hidden verifier (`tasks/bme-169-npjdigitalme-echograph-system-for/tests/`), with **zero access to `solution/`** until the native Harbor 0.28.0 `oracle` execution.

- **Public SHA-256 integrity**: All 10 public files match `PUBLIC-HANDOFF.md` bit-for-bit.
- **Day-1 anonymity & provenance**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Upstream MIT notice is preserved intact in `environment/LICENSE`.
- **Container & runtime hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OMP env vars, and stores clean reference copies of `utils.py`, `reader.py`, `relation.py`, and `rewards.py` under `/opt/reader/`.
- **Real-BME-systems authenticity**: Verified authentic echocardiography report relation-extraction & streaming review service calibration task built directly on the upstream PyTorch `RelationExtractor` (`_compute_span_pair_embeddings`, `_compute_relation_scores`, `score`), `utils.py` (`tokenize`, `get_entity`), `reader.py` (`materialize`, `extract`), and `rewards.py` (`exact_entity_token_*_reward`, `compute_reward`). All hidden regime edge log-potentials are generated live through the clean `/opt/reader/relation.py` + `/opt/reader/reader.py` scoring pipeline.
- **Contract clarity**: `CONTRACT.md` is unambiguous across all interfaces, state equations, exact audit semantics, and all 6 pooled/per-regime loss formulas and ceilings. *(Minor cosmetic note: `instruction.md` still refers to "five simultaneous accuracy requirements" while `CONTRACT.md` authoritatively specifies all six losses including `Escalation`; this introduces no ambiguity because `instruction.md` explicitly delegates the full specification to `CONTRACT.md`.)*

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Implemented cleanly in five files under `tasks/bme-169-npjdigitalme-echograph-system-for/tests/` (no `tests/Dockerfile`; native Harbor 0.28.0 main-container execution, fully offline, deterministic fixed seeds, `trap cleanup EXIT`, crash-safe fallback writer):

- [`test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/test.sh): Entrypoint managing temp cleanup, `OPENBLAS/OMP/MKL_NUM_THREADS=1`, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output.
- [`engine.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/engine.py): Pure float64 reference implementation of `CONTRACT.md` clinical fact accounting, legality validation, state transition `(q, h, U, S)`, exact forward target law `P` propagation (`post_U[z, q, h, U]` and `post_S[z, q, h, S]`), and all 6 loss metrics.
- [`scenarios.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/scenarios.py): Seeded generator producing 4 adversarial clinical/operational regimes (68 streams × 4 batches × 5 fields = 272 streams, 1,088 batches, 5,440 fields) using clean `/opt/reader/relation.py` + `/opt/reader/reader.py`, plus 14 adversarial standalone audit fixtures and 5 boundary/numerical/interface stress streams.
- [`worker_runner.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/worker_runner.py): Single persistent isolated worker subprocess communicating over dedicated binary pipe FDs with `sys.stdout` capture, input non-mutation checks, and strict primitive Python type checks (`type(x) is int`, `type(res) is list`).
- [`grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for/tests/grader.py): Master orchestrator evaluating **8 distinct hidden verification families** (64 total hidden checks):

| # | Hidden Family | Checks | Scope |
|---|---|---:|---|
| 1 | `integrity_and_upstream_preservation` | 5 | Byte-identical `utils.py` & `reader.py`; `RelationExtractor` is `torch.nn.Module`; float64 `score()` max abs diff `< 1e-12` across multi-shape inputs; exact legacy `compute_reward` (`simple`, `partial`, `complete`, `all`, empty inputs) |
| 2 | `audit_standalone_and_materialized` | 16 | 14 adversarial standalone cases (empty inputs, arbitrary string IDs, reordered keys, case folding, literal units/numbers, `MEAS` dependent on non-`MEAS` root = weight 10, repeated fact multiplicity, dependent multiplicity, edge/label mismatch, swapped roots) + materialized consistency on boundary and streaming fields |
| 3 | `boundary_and_edge_cases` | 6 | `N in {2,3,4,5}`, `G in {1..6}`, 48-token sentences with slashes/trailing periods, extreme `±12.0` potentials, unique surviving legal vector under port collisions, strict non-mutation, zero stdout, and interleaved-stream determinism replay |
| 4 | `regime_valve_pressure` | 7 | 68×4×5 streams: valvular regurgitation & strong queue-pressure mode feedback (`P(h'>0) = [0.36, 0.59, 0.75, 0.77]`, `E[U'] = 9.29`) |
| 5 | `regime_escalation_cascade` | 7 | 68×4×5 streams: heavy `MEAS` roots & strong escalation mode-switching cascade (`P(h'>0) = [0.37, 0.66, 0.70, 0.72]`, `E[U'] = 10.00`) |
| 6 | `regime_port_contention` | 7 | 68×4×5 streams: dense intra-sentence port collisions (`G=3..5`), high optionality, identical roots (`multiplicity=2`) (`P(h'>0) = [0.35, 0.63, 0.70, 0.71]`, `E[U'] = 9.49`) |
| 7 | `regime_nonstationary_drift` | 7 | 68×4×5 streams: non-stationary cross-batch shift (calm -> surge + bridge flip -> sustained escalation -> corrective recovery, `P(h'>0) = [0.13, 0.94, 0.79, 0.16]`, `E[U'] = 9.77`) |
| 8 | `pooled_sla_and_resources` | 9 | All 6 pooled SLAs across all 272 streams + clean worker exit, zero raw stdout, peak combined RSS `<= 3,145,728 KiB` (3 GiB), and wall time `<= 560.0 s` |

---

## 3. Mandatory Discrimination Control Matrix (`authoring/.../b-controls/`)

All **6 independent wrong controls** (4 mandatory controls + archived Round 0 winning strategy + extra full-batch joint coordinate-descent control) were evaluated against the frozen hidden verifier. **All 6 failed with `reward = 0.0`**:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Ann (`<=0.0370`) | Pooled Fact (`<=0.1345`) | Pooled Flow (`<=0.1150`) | Pooled Div (`<=0.1375`) | Pooled Prefix (`<=1.215`) | Pooled Esc (`<=1.230`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 8 / 35 | 7 | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Drops `torch.nn.Module` / stubs `score()` | **0.0** | 2 / 3 | 1 (integrity) | — | — | — | — | — | — |
| `ctrl3_decoupled_marginal` | Exact `P(x)` marginal quantization per field, uncoupled rows | **0.0** | 39 / 64 | 5 | **0.0586** | 0.0753 | **0.1538** | **0.2113** | **2.9840** | **3.2251** |
| `ctrl4_strong_competent_baseline` | Exact-`P` sequential per-field coupled greedy + coordinate descent | **0.0** | 54 / 64 | 5 | 0.0282 | 0.0851 | 0.0850 | 0.1189 | **2.0011** | **1.8499** |
| `ctrl5_r0_winner` | Archived Round 0 winning strategy (`a-controls/r0_winner`) | **0.0** | 34 / 64 | 5 | **0.3035** | **0.3337** | **0.4269** | **0.3721** | **8.8867** | **14.0878** |
| `ctrl6_strong_batch_joint_coord` | Exact-`P` full-batch 16×5 joint coordinate descent across all 6 losses | **0.0** | 49 / 64 | 5 | **0.0460** | 0.0947 | 0.1102 | 0.1330 | **1.3908** | **1.2750** |

Key discrimination takeaways:
- `ctrl4_strong_competent_baseline` passes all integrity, audit, boundary, resource, and local field losses (`Annotation`, `Fact`, `Flow`, `Diversion`) yet decisively fails BOTH `Prefix` (`2.0011 > 1.215`) and `Escalation` (`1.8499 > 1.230`) across all 4 regimes and pooled.
- Even `ctrl6_strong_batch_joint_coord` (jointly sweeping all 16×5 batch cells over all 6 losses without cross-batch continuation coupling) decisively fails 3 competing axes (`Annotation = 0.0460 > 0.0370`, `Prefix = 1.3908 > 1.215`, `Escalation = 1.2750 > 1.230`) across all 5 statistical families.
- The archived Round 0 winning strategy (`ctrl5_r0_winner`) fails all 6 axes across all 5 statistical families by wide margins.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Oracle Headroom

Executed natively via `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, `64/64` passed, `0` Harbor exceptions, verifier elapsed **`28.734 s`** (`task.toml` `verifier.timeout_sec = 600.0 s` provides **20.9×** safety margin, well above the `>= 4×` requirement), combined peak RSS **`1,098,976 KiB` (`1,073.2 MiB` <= `3,072 MiB`)**.
- **`nop`**: `reward = 0.0`, `8/35` passed, `0` Harbor exceptions, verifier elapsed **`3.157 s`**.

### Oracle vs Ceilings & Fair Headroom (All 30 Continuous SLAs >= 17.9%)

| Scope | Annotation | Fact | Flow | Diversion | Prefix | Escalation |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled Oracle** | 0.027555 | 0.074422 | 0.067780 | 0.083059 | 0.997068 | 0.989772 |
| **Pooled Ceiling** | 0.0370 | 0.1345 | 0.1150 | 0.1375 | 1.2150 | 1.2300 |
| **Pooled Headroom** | **+25.5%** | **+44.7%** | **+41.1%** | **+39.6%** | **+17.9%** | **+19.5%** |
| `regime_valve_pressure` | 0.028255 (+25.3%) | 0.073350 (+46.5%) | 0.064818 (+45.3%) | 0.078587 (+44.3%) | 0.997019 (+19.6%) | 0.997524 (+20.8%) |
| `regime_escalation_cascade` | 0.027840 (+26.3%) | 0.076187 (+44.4%) | 0.069703 (+41.2%) | 0.084535 (+40.0%) | 1.014010 (+18.2%) | 1.011584 (+19.7%) |
| `regime_port_contention` | 0.026366 (+30.2%) | 0.072689 (+46.9%) | 0.063159 (+46.7%) | 0.077767 (+44.8%) | 0.976292 (+21.3%) | 0.964649 (+23.4%) |
| `regime_nonstationary_drift` | 0.027722 (+26.7%) | 0.075407 (+45.0%) | 0.072988 (+38.4%) | 0.090695 (+35.7%) | 1.000950 (+19.3%) | 0.985333 (+21.8%) |
| **Per-Regime Ceiling** | 0.0378 | 0.1370 | 0.1185 | 0.1410 | 1.2400 | 1.2600 |

- Every single pooled and per-regime SLA clears with **`>= 17.9%` fair oracle headroom**, and the two tightest binding axes (`Prefix` at `+17.9%` and `Escalation` at `+19.5%`) sit squarely inside the `15%–24%` calibration sweet spot.
- Temporary verification Docker image `bmebench-b-bme-169-npjdigitalme-echograph-system-for:verify` has been cleanly removed.

**Verdict**: **`ready_for_c`**.
