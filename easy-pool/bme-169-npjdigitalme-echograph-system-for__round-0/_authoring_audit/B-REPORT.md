# Role B Independent Blind Verification Report

- **Task ID**: `bme-169-npjdigitalme-echograph-system-for`
- **Theme / Stack**: `T11_BHI` / `neuro-signal` (ARM64 CPU, `bmebench-base-neuro-signal:arm64`)
- **Status**: `ready_for_c`
- **Blind Independence**: Full hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/workloads.py`) was designed, implemented, and validated against all four independent discrimination controls strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before inspecting `solution/`.

---

## 1. Pre-Check Audit

1. **Day-1 Anonymity & Zero Provenance Leaks**: Verified `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. The unmodified MIT license copyright notice remains in `environment/LICENSE`.
2. **Container & Runtime Compliance**: `environment/Dockerfile` builds from `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins single-threaded BLAS/OMP, and preserves clean reference copies of `utils.py`, `reader.py`, `relation.py`, and `LICENSE` under `/opt/reader/`.
3. **Real-BME-Systems Authenticity**: Anchored directly in the upstream echocardiography entity/relation graph scoring stack (`RelationExtractor` PyTorch span-pair embedding + relation scorer in `relation.py`, `reader.extract`/`materialize` adapter in `reader.py`, clinical text `tokenize`/`get_entity` in `utils.py`, and RadGraph/EchoGraph-style entity-relation F1 rewards in `rewards.py`).
4. **Contract Consistency (`CONTRACT.md`)**: Mathematically complete, unambiguous, and contradiction-free across the 3-state HMM target law $P(X)$, `(port, destination)` legality constraints, clinical multiset fact accounting (weight 10 for `MEAS`, weight 1 otherwise), and all 5 pooled and per-regime quantitative gates.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Files in `tasks/bme-169-npjdigitalme-echograph-system-for/tests/`:
- `test.sh` (executable Harbor 0.28.0 main-container entrypoint; `trap cleanup EXIT`; `timeout -k 10 560`; fallback crash/timeout JSON + `reward.txt` guard)
- `verify.py` (independent exact float64 log-space HMM forward-backward inference, exact posterior Markov DP for $P(S)$, exact audit fact counter loaded against clean `/opt/reader/` copies, immutability/determinism/stdout/memory checks)
- `workloads.py` (deterministic synthetic echocardiography audit workload generator producing edge potentials genuinely through `/opt/reader/reader.extract` and `/opt/reader/relation.RelationExtractor`)

### Verification Families (174 Total Hidden Checks)

| Family | Checks | What It Verifies |
|---|---:|---|
| `integrity_and_anti_bypass` | 4 | SHA-256 unchanged `utils.py`/`reader.py`; `RelationExtractor` `nn.Module` & scoring head logit identity (`<1e-12`); legacy reward levels (`simple`, `partial`, `complete`, `all`, empty); peak RSS `<= 3 GiB` |
| `audit_reward_adversarial` | 8 | Exact `[matched, hyp, ref]` integer counts: case folding on tokens only, literal units/numbers (`55%` vs `55`), bare roots, no partial credit, duplicate-root multiset (`2 vs 1`, `2 vs 2`), duplicate dependents on one root, swapped root order/IDs, `OBS-DP`/`OBS-DA` assertion sensitivity, input immutability, zero stdout |
| `structural_legality_and_boundaries` | 5 | Minimum (`N=2, G=1`), forced bipartite `(port, dest)` matching, cross-kind/cross-type port collision forcing omission despite `+22` log-weight, extreme potentials at exact `[-12, +12]` bounds, maximum (`N=16, G=6`, exact 48 tokens with slashes & trailing periods); determinism, immutability, legality, exact audit counts on all 16 replicas |
| `R01_boundary_disagreement` .. `R12_extreme_potentials_shifts` | 144 (12×12) | 12 distinct clinical/statistical echocardiography regimes × 12 packets each: overlapping phrase boundaries, assertion polarity shifts, attachment ambiguity, port-exclusion coupling, measurement-heavy high stakes ($B=20$), 10:1 mixed-mass asymmetry ($B=11$), strong Markov persistence, oscillating anti-correlation, short high-granularity packets ($N \in [2,4]$), long non-stationary section drift ($N \in [12,16]$), duplicate-fact/lexical traps, and extreme sharp shifts |
| `regime_gates` | 12 | All 5 individual regime maximums (`Span <= 0.001005`, `Edge <= 0.001625`, `Fact <= 0.01295`, `Adjacent <= 0.00860`, `Packet <= 1.200`) checked in float64 without rounding |
| `pooled_gate` | 1 | All 5 pooled arithmetic-mean maximums (`Span <= 0.000930`, `Edge <= 0.001525`, `Fact <= 0.01062`, `Adjacent <= 0.00597`, `Packet <= 1.105`) |

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

All controls live privately under `authoring/bme-169-npjdigitalme-echograph-system-for/b-controls/` (never inside `tasks/`) and were executed fresh against `/tests/test.sh` in Docker (`--rm`):

| Control | Description | Reward | Pass / Total | Pooled Span (`<=0.000930`) | Pooled Edge (`<=0.001525`) | Pooled Fact (`<=0.01062`) | Pooled Adjacent (`<=0.00597`) | Pooled Packet (`<=1.105`) | Failing Regime Gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 4 / 174 | N/A | N/A | N/A | N/A | N/A | 12 / 12 |
| `ctrl2_standalone_bypass` | Tampered scoring head + 16× greedy MAP replica | **0.0** | 160 / 174 | 0.229074 (FAIL) | 0.488032 (FAIL) | 0.849459 (FAIL) | 0.674857 (FAIL) | 20.2876 (FAIL) | 12 / 12 (+ integrity fail) |
| `ctrl3_decoupled` | Exact audit + exact HMM marginals + per-sentence Hamilton rounding, uncoupled across sentences | **0.0** | 161 / 174 | 0.000658 (OK) | 0.001258 (OK) | 0.002809 (OK) | 0.010005 (FAIL) | 3.2223 (FAIL) | 12 / 12 |
| `ctrl4_strong_competent` | Exact audit + exact HMM forward-backward + stratified posterior Markov path sampling + conditional mode-stratified Hamilton rounding + greedy adjacent 2-swaps | **0.0** | 161 / 174 | 0.000799 (OK) | 0.001448 (OK) | 0.003332 (OK) | 0.002422 (OK) | 2.6051 (FAIL) | 12 / 12 (`span`, `edge`, `packet`) |
| `ctrl5_hamilton_plus_greedy_swap` | Exact audit + exact HMM + exact $P(S)$ mid-quantiles + per-sentence Hamilton rounding + 6-sweep joint Adjacent+Packet 2-swap local search | **0.0** | 166 / 174 | 0.000658 (OK) | 0.001258 (OK) | 0.002809 (OK) | 0.002170 (OK) | 1.3080 (FAIL) | 7 / 12 (`span`, `edge`, `packet`) |

Every wrong control—including two genuinely competent, bug-free classical HMM baselines (`ctrl4` and `ctrl5`)—scored `0.0`, failing across multiple competing axes (`span`, `edge`, `packet`) and 7–12 distinct regimes.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively with `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, **174 / 174 passed**, `0` exceptions, verify time **`3.957 s`** (timeout `600.0 s` → **151×** margin), peak RSS **`522.81 MiB`** (`<= 3072 MiB`).
- **`nop`**: `reward = 0.0`, **4 / 174 passed** (`170` failed), `0` exceptions, verify time **`1.217 s`**, peak RSS **`514.93 MiB`**.

### Oracle Quantitative Performance & Headroom

| Axis | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle (Regime) | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Span** | `0.0003405` | `0.0009300` | **63.39%** | `0.0007421` (`R02_assertion_polarity_shift`) | `0.0010050` | **26.16%** |
| **Edge** | `0.0006090` | `0.0015250` | **60.07%** | `0.0008559` (`R03_attachment_ambiguity`) | `0.0016250` | **47.33%** |
| **Fact** | `0.0027958` | `0.0106200` | **73.67%** | `0.0040848` (`R04_port_exclusion_coupling`) | `0.0129500` | **68.46%** |
| **Adjacent** | `0.0025805` | `0.0059700` | **56.78%** | `0.0049901` (`R01_boundary_disagreement`) | `0.0086000` | **41.98%** |
| **Packet** | `0.8895669` | `1.1050000` | **19.50%** | `0.9497760` (`R01_boundary_disagreement`) | `1.2000000` | **20.85%** |

All five continuous axes exceed the `>= 15%` fair oracle headroom requirement on both pooled and worst-case regime metrics, with the binding `Packet` axis positioned cleanly in the `15%–24%` sweet spot (`19.50%` pooled / `20.85%` worst regime).

### Docker & Workspace Hygiene
- Removed manual verification image `bmebench-b-bme-169-npjdigitalme-echograph-system-for:verify`; zero stray containers or images remain.
- Cleaned unused prior files from `tasks/bme-169-npjdigitalme-echograph-system-for/tests/` so it contains strictly `test.sh`, `verify.py`, and `workloads.py`, and confirmed `oracle=1.0` / `nop=0.0` afterward.
