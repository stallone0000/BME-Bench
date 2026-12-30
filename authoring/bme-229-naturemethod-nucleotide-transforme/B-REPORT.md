# Role B Blind Independent Verification Report — `bme-229-naturemethod-nucleotide-transforme` (Round 2)

## 1. Pre-Check & Authenticity Audit

- **Blind Independence**: All agent-visible files (`instruction.md`, `task.toml`, `environment/*`, `PUBLIC-HANDOFF.md`) were audited first and verified against the 8 SHA-256 checksums in `PUBLIC-HANDOFF.md`. The entire hidden verifier (`tests/`) was designed and written strictly from `environment/CONTRACT.md` prior to inspecting `solution/solve.sh` or `A-REPORT.md`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, and `environment/*` (retaining only the required upstream corporate copyright/CC BY-NC-SA 4.0 headers documented in `PUBLIC-HANDOFF.md`).
- **Environment & Architecture**: `environment/Dockerfile` uses the authorized `bmebench-base-compbio-gpu:arm64` base image, retains default `root` user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`. `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Confirmed genuine adaptation of the upstream DNA k-mer tokenizer (`KmersTokenizer`), `MultiHeadAttention`, `SelfAttentionBlock`, `LMHead`, and `Encoder` into a causal rolling KV-cache and log-attention-bias compilation problem with banked address ports, permanent pinning and next-call bank stalls (`pinned` / `busy`), mandatory per-view row/trace reuse (`B` / `D`), 2-block interval rollout (`Q`), 58 independent per-epoch conservation equations (`<= 1e-6`), and 6 coupled fidelity axes.

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

Harbor 0.28.0 copies `tasks/bme-229-naturemethod-nucleotide-transforme/tests/` into `/tests/` inside the `main` container after agent exit and runs `/tests/test.sh`.

| File | Responsibility |
|---|---|
| `tests/pristine/{layers,model,tokenizers}.py` | Pristine reference copies for byte-integrity validation and independent replay. |
| `tests/regimes.py` | Independent deterministic generator (`seed` space `2290001+`) producing 6 distinct adversarial regimes × 4 independent scans × 4 epochs (`96` scored calls) plus exact `KmersTokenizer` base-span interval membership `F`. |
| `tests/compiler_worker.py` | Isolated child process (`python3 -I`, empty `child_cwd`, separate `TMPDIR`, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`) communicating via dedicated binary pipe FDs; enforces non-mutation of inputs/weights/module attributes, audit hook blocking subprocesses/network/file writes/snooping during `plan()`, and strict dense CPU `torch.Tensor` return types. |
| `tests/replay_core.py` | Independent pristine replay worker owning all state transitions (`B`, `D`, `U`, `M[0]`, `M[1]`, `Q`, `E`, `L`, `A`, `retired`, `pinned`, `busy`), running `smoke` + `96` scored calls + `3` interleaved repeats (`<= 1e-12` bias repeatability), and verifying peak RSS sum (`< 3145728` KiB), `<= 10s` child exit, and `<= 560s` worker budget. |
| `tests/driver.py` & `tests/test.sh` | Static marker/byte integrity checks, `/workspace` immutability verification, `580s`/`590s` timeout watchdogs, cleanup trap, and guaranteed emission of `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |

### 12 Verification Families (`58` Mandatory Checks)

1. `static_integrity` (4 checks): pristine `model.py`/`tokenizers.py`, exact `# BEGIN COMPILER`..`# END COMPILER` boundary bytes in `layers.py`, valid AST syntax and `@staticmethod plan`.
2. `runtime_isolation_and_resources` (6 checks): workspace unmodified, 96/96 scored calls completed, 0 runtime violations, compiler child exits cleanly within 10s, `worker_maxrss + child_maxrss < 3 GiB`, within worker/driver time budgets.
3. `smoke_and_repeatability` (4 checks): exact `smoke.py` panel + 3 interleaved repeats (epoch 0, epoch 2, epoch 3 re-invoked with original `History` after unrelated scans: exact `ids` equality and `max |Δbias| <= 1e-12`).
4. `address_and_lock_commitments` (1 aggregate check over 96 calls): 6 slots per bank, `>= 2` distinct masked banks per view, `<= 4` admissions/step, `<= 9` admissions/scan, `<= 1` admission/bank/step, zero retired re-entry, exact float64 equality on `pinned` or `busy`-bank retained biases.
5. `per_epoch_conservation` (1 aggregate check over 96 calls): `<= 1e-6` on intact `E[0]` channel means (`[18]`), masked `E[1:4]` channel means (`[18]`), and block-0 direct / block-2 rollout interval mass means `A[[0, 2]]` (`[2, 3, 4]`).
6–11. Six Adversarial Hidden Regimes (6 Worst-limit checks each = 36 checks):
   - `regime_1_steady_turnover`: balanced loci (`N=96–104`), ~42% annotated interval coverage, ~50% per-epoch mask turnover.
   - `regime_2_n_fragmented_boundaries`: high-`N` fragmented tokenization (`N=118–121`, 1-mer leftovers & `N` tokens), exact token-boundary touches (0 overlap) and 6-mer tokens straddling adjacent intervals (multi-interval membership).
   - `regime_3_bank_rotating_skew`: heavy mask skew (8 masks in rotating primary bank + 4 in secondary/tertiary banks) rotating across banks every epoch to stress 1-write-per-bank ports and `busy` stalls.
   - `regime_4_disjoint_churn_drift`: 75–83% per-epoch mask churn and low cross-view mask overlap to stress `Drift`, `Response`, and stale row reuse.
   - `regime_5_hotspot_flip_reentry`: correlated multi-view interval hotspots jumping across intervals and flipping back at epoch 3 to stress no-re-entry of retired positions and stale interval traces `D`.
   - `regime_6_gc_skew_high_compression`: long GC/AT-domain skewed loci (`528–556` bp, `N=96–112`), 1 compact 38 bp motif interval + 3 moderate intervals, asymmetric per-view churn.
12. `fidelity_pooled_limits` (6 checks): pooled mean across the 6 regimes `<=` pooled limits on all 6 axes.

---

## 3. Wrong-Control Discrimination Matrix (6 Independent Controls)

All controls were executed in isolated offline Docker containers (`--rm --cpus=2`, thread limits = 2) against the finalized frozen `/tests/test.sh`. Control workspaces live privately under `authoring/bme-229-naturemethod-nucleotide-transforme/b-controls/r2/`.

| Control | Description | Reward | Checks (Pass/Fail) | Failed Families | Max Cons. Err | Wall Sec | Key Failure Mode |
|---|---|---:|---:|---:|---:|---:|---|
| `nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 9 / 49 | 11 / 12 | `inf` | 4.64s | Crashes immediately on smoke panel |
| `standalone_bypass` | Valid markers; ignores `panel.model`; bank-balanced heuristic + zero bias | **0.0** | 21 / 37 | 9 / 12 | `8.11e-1` | 6.26s | Fails commitments (1 call), conservation (96/96), all 6 regimes & pooled |
| `decoupled_static` | Uses `Encoder` dense attention + State-only Adam bias fit; ignores conservation & coupling | **0.0** | 47 / 11 | 8 / 12 | `3.74e-1` | 15.51s | Fails conservation (96/96), Occupancy (all 6 regimes + pooled), Cache (pooled + R6), Readout (R6) |
| `r1_winner_archived` | Exact verbatim Round 1 winning `gpt-6.2-sol medium` submission (`a-controls/r1_winner/layers.py`) | **0.0** | 56 / 2 | 2 / 12 | `9.17e-3` | 241.74s | Fails `address_and_lock_commitments` (58/96 calls violate Round 2 `pinned`/`busy` locks) & `per_epoch_conservation` (96/96 calls miss 2-block rollout conservation) |
| `strong_competent_baseline` | Independent full Round 2 solver (attention+staleness swaps, exact `pinned`/`busy` locks, L-BFGS + damped Gauss-Newton conservation) | **0.0** | 15 / 43 | 8 / 12 | `7.50e-2` | 53.90s | Passes all 96 commitments; fails conservation (39/96) and all 6 fidelity axes (`State=0.264`, `Readout=0.214`, `Cache=0.221`, `Drift=0.215`) |
| `strong_competent_v2` | Ultra-strong full Round 2 solver (Gram init + BFGS + exact Jacobian conservation + Round 2 locks/rollout, greedy admission spending without bank-stall reserve) | **0.0** | 53 / 5 | 3 / 12 | `5.35e-2` | 265.29s | Passes all 96 commitments; fails `per_epoch_conservation` (47/96 calls after bank stalls deplete DOF), `regime_6` (`Readout=0.1339 > 0.121`, `Drift=0.1805 > 0.174`), and `fidelity_pooled_limits` (`Readout=0.1118 > 0.109`, `Drift=0.1571 > 0.156`) |

Every single wrong control (6/6, including both the verbatim archived Round 1 winner and two distinct full Round 2 strong-competent baselines) scored **0.0**.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` with zero exceptions:

- **`oracle`**: `reward.txt = 1.0`, `58/58` checks passed, `0` Harbor exceptions.
  - Driver verify time: **`103.15 s`** (`worker_sec = 101.80 s`, `child_exit_sec = 0.48 s`).
  - Timeout ratio: `600.0 / 103.15 = 5.82×` (exceeds `>= 4×` requirement).
  - Peak RSS sum: `684,028 + 849,216 = 1,533,244 KiB` (`1.46 GiB < 3.00 GiB` limit).
  - Max conservation error across all 96 calls: **`9.43e-9`** (`<= 1e-6`).
  - All 3 interleaved repeats: exact `ids` equality and `max |Δbias| = 0.0 <= 1e-12`.
- **`nop`**: `reward.txt = 0.0`, `9/58` checks passed, `0` Harbor exceptions, total job runtime `17 s`.

### Oracle Quantitative Headroom Table (All 12 Continuous SLA Axes)

| Axis | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst | Worst Limit | Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **State** | 0.125664 | 0.158 | **20.47%** | 0.140208 | 0.174 | **19.42%** |
| **Response** | 0.078173 | 0.101 | **22.60%** | 0.087918 | 0.110 | **20.07%** |
| **Occupancy** | 0.034223 | 0.045 | **23.95%** | 0.037240 | 0.049 | **24.00%** |
| **Readout** | 0.085250 | 0.109 | **21.79%** | 0.102236 | 0.121 | **15.51%** |
| **Cache** | 0.103561 | 0.131 | **20.95%** | 0.113008 | 0.141 | **19.85%** |
| **Drift** | 0.121563 | 0.156 | **22.08%** | 0.141360 | 0.174 | **18.76%** |

All 12 continuous axes sit strictly within the **`15.51% – 24.00%`** fair oracle headroom band.

### Oracle Per-Regime Breakdown

| Regime | State | Response | Occupancy | Readout | Cache | Drift |
|---|---:|---:|---:|---:|---:|---:|
| `regime_1_steady_turnover` | 0.13064 | 0.08155 | 0.03530 | 0.08481 | 0.11245 | 0.11639 |
| `regime_2_n_fragmented_boundaries` | 0.11279 | 0.06514 | 0.03195 | 0.07792 | 0.09202 | 0.10757 |
| `regime_3_bank_rotating_skew` | 0.11670 | 0.07472 | 0.03257 | 0.07642 | 0.09691 | 0.11229 |
| `regime_4_disjoint_churn_drift` | 0.13925 | 0.08792 | 0.03647 | 0.09384 | 0.11301 | 0.13945 |
| `regime_5_hotspot_flip_reentry` | 0.11439 | 0.07478 | 0.03181 | 0.07627 | 0.09598 | 0.11231 |
| `regime_6_gc_skew_high_compression` | 0.14021 | 0.08493 | 0.03724 | 0.10224 | 0.11101 | 0.14136 |

---

## 5. Hygiene & Verdict

- Temporary verification image `bmebench-b-bme-229-naturemethod-nucleotide-transforme:verify` removed; zero orphaned Docker containers.
- Zero control artifacts or temporary files inside `tasks/bme-229-naturemethod-nucleotide-transforme/`.
- **Verdict**: **`ready_for_c`**.
