# Role B Blind Independent Verifier Report (Round 1)

- **Task ID**: `bme-234-nucleicacids-consequmi-an-error-fr`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu`
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited strictly prior to inspecting `solution/`:

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed (`0` hits for paper title/authors/DOI/arXiv/GitHub URLs, upstream project names, local usernames, hostnames, internal paths, or mirrors; `0` symlinks; `tests/tiles.npz` zip headers carry `(1980, 1, 1, 0, 0, 0)` timestamps and empty comments).
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64` and retains default root user for Harbor Codex compatibility.
- **Real-BME-Systems Authenticity**: Confirmed. `environment/features.py` (`CountsFeatureEncoder._post_process_pileup` with symmetric indel fill and forward/reverse strand feature indices) and `environment/labels.py` (`HaploidLabelScheme.decode_consensus`, `_phred`) are authentic upstream nanopore consensus components coupled via `environment/pipeline.py` on real aligned human nanopore read windows (`tests/tiles.npz`, 10 loci across 22–48 reads and 810–1215 columns).
- **Contract Clarity**: `environment/CONTRACT.md` unambiguously defines the strand-aware support formula `2(f+r) + min(f,r)`, `*ACGT` tie-breaking, exact diagnostic tensor `Z` (`(N, 4, H, 2)` with `ddof=0` population standard deviation and `0.05` floor), exact 3-capacity nested endpoint-balanced read representation (`m in {1, 2, 3}`), stopped-replay locking rule, 4-block error formula with `0.15` std floor, and exact inclusive pooled/per-regime ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 copies `tasks/bme-234-nucleicacids-consequmi-an-error-fr/tests/` into `/tests/` inside the `main` container after agent exit and executes `/tests/test.sh`:

- `tests/test.sh`: Enforces 2-thread CPU determinism (`OPENBLAS/OMP/MKL/TORCH/NUMEXPR_NUM_THREADS=2`), compiles `tests/ref_lev.cpp` into an ephemeral `mktemp -d` directory cleaned via `trap cleanup EXIT`, executes `tests/verify.py` offline against `/workspace`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written.
- `tests/ref_lev.cpp`: Independent C++17 unit-cost global Levenshtein distance and batch ungapped-sequence metric kernel (`lev_u8`, `batch_seq_metrics`).
- `tests/workloads.py`: Deterministic, fixed-seed workload generator producing read-only arrays (`flags.writeable = False`) spanning all 10 real nanopore tiles in `tests/tiles.npz` plus targeted adversarial probes.
- `tests/verify.py`: Independent reference encoder/decoder/diagnostics/stopped-replay evaluator organized into **10 distinct hidden families (48 scored checks covering 560 real nanopore quality windows + 16 unit/boundary/determinism probes)**:

| # | Hidden Family | Checks | Scope & Invariants Enforced |
|---|---|---:|---|
| 1 | `integration_and_antibypass` | 4 | Byte-exact `pipeline.py` SHA-256, preserved `features.py`/`labels.py` prefixes through method docstrings, zero stdout leakage, runtime call-trace proving execution genuinely traverses `_post_process_pileup` -> `project` -> `decode_consensus` -> `compress` with read-only inputs. |
| 2 | `direct_encoder_probes` | 3 | Direct `CountsFeatureEncoder().project(SimpleNamespace(features=...))` calls testing strand-balance superiority (`(5f,5r)` beats `(12f,0r)`), exact `*ACGT` ties, extreme counts, and 4,096 sparse random count rows (`<= 1e-8` abs error & row-sum error). |
| 3 | `direct_decoder_probes` | 4 | Direct `HaploidLabelScheme().compress(...)` calls **without** `self.paths`: empty consensus (`F=""`) with gap confidence uncertainty, `max(sigma, 0.05)` floor + `ddof=0` vs `ddof=1` discrimination, complex global Levenshtein edits (no end-gap discount, exact `0.0`/`1.0` confidences), and `N=64, H=6` probe (`<= 1e-8` on all `Z` entries). |
| 4 | `boundary_and_structural_regimes` | 9 | Full supported envelope: minimum size (`R=2, M=1, N=2, H=1, k=1`), all-invariant archive (`active.any()==False`), empty-consensus archive, heavy consecutive insertions after the final major column, duplicate `paths` rows & duplicate `(start, end)` endpoint pairs, unbalanced `paths` with `k=3R`, max reads (`R=64, H=8`), max width (`M=768` archive), and max paths/depths (`N=256, H=8` archive). |
| 5 | `determinism_and_isolation` | 3 | Two fresh Python subprocesses (`60s` timeout, 2 threads) running Window A -> B vs. reversed interleaving B -> A -> A, asserting bit-for-bit identical `gapped`, `confidence`, `Z`, and ordered `ids` with zero stdout. |
| 6 | `quality_regime_0_balanced_uniform` | 5 | 140 real nanopore windows (all 10 tiles, `R=20..26`, `d=4`, `N=80..104`, endpoint-anchored `H in {4,5}`, balanced strands, uniform arrival): exact `gapped`/`confidence`/`Z`, exact `m in {1,2,3}` nested read representation, and all 4 regime ceilings. |
| 7 | `quality_regime_1_strand_skew_uniform` | 5 | 140 real nanopore windows (strand-skewed ~72% alternating fwd/rev, uniform arrival): exactness, `m in {1,2,3}` nested read representation, and all 4 regime ceilings. |
| 8 | `quality_regime_2_balanced_strand_wave` | 5 | 140 real nanopore windows (balanced strands, strand-clustered wave arrival in middle slots): exactness, `m in {1,2,3}` nested read representation, and all 4 regime ceilings. |
| 9 | `quality_regime_3_strand_skew_burst` | 5 | 140 real nanopore windows (strand-skewed, multi-wave bursty arrival in middle slots): exactness, `m in {1,2,3}` nested read representation, and all 4 regime ceilings. |
| 10 | `pooled_sla_and_resource_budget` | 5 | Pooled 560-window arithmetic means against all 4 `CONTRACT.md` pooled ceilings (zero extra tolerance) plus peak memory strictly below `3 GiB` (`ru_maxrss` + CUDA peak). |

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls)

All controls were stored privately under `authoring/bme-234-nucleicacids-consequmi-an-error-fr/b-controls/` and executed inside `bmebench-b-bme-234-nucleicacids-consequmi-an-error-fr:verify` with `--cpus=2` and 2-thread BLAS/OMP limits:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Block Errors `[B0, B1, B2, B3]` |
|---|---|---:|---:|---:|---|
| `r1_ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `4 / 46` | `10 / 10` | N/A |
| `r1_ctrl2_bypass` | Standalone bypass replacing `pipeline.py` and skipping encoder/decoder | `0.0` | `6 / 48` | `9 / 10` | N/A |
| `r1_ctrl3_decoupled_r0_style` | **Archived Round-0 winning strategy**: exact encoder + exact `Z` + unconstrained 1-swap `k`-subset optimization ignoring nested 3-capacity endpoint matchings & stopped replay | `0.0` | `19 / 48` | `6 / 10` | N/A (fails 3-capacity invariant on 560/560 windows) |
| `r1_ctrl4_strong_unint_only` | **Strong Competent Baseline A**: exact encoder + exact `Z` + exact 3-capacity nested matchings + 50k-step compiled C++ joint 3-layer alternating-cycle SA, optimizing uninterrupted protocol `p=0` only | `0.0` | `33 / 48` | `5 / 10` | `[0.04436, 0.02971, 0.05506, 0.04285]` (fails B0, B2, B3 pooled & all 4 regimes) |
| `r1_ctrl5_strong_seq_3stage` | **Strong Competent Baseline B**: exact encoder + exact `Z` + exact 3-capacity nested matchings + BOTH uninterrupted & stopped-replay protocols + inverse-ceiling weights + 60k-step compiled C++ alternating-cycle SA, optimizing sequentially `M1 -> M2 -> M3` (residual-coupled greedy 3-stage without joint cross-layer swaps) | `0.0` | `40 / 48` | `5 / 10` | `[0.03611, 0.02584, 0.04564, 0.03430]` (fails B0, B2, B3 pooled & all 4 regimes on B3 + Reg 2 on B0) |
| `r1_ctrl6_strong_24cyc_joint` | **Strong Competent Baseline C**: exact encoder + exact `Z` + exact 3-capacity nested matchings + BOTH protocols + joint 3-layer exact 2-cycle & 4-cycle steepest-descent local search (without general alternating cycles / SA) | `0.0` | `28 / 48` | `5 / 10` | `[0.07573, 0.05000, 0.08874, 0.07595]` (fails all 4 blocks pooled & all 4 regimes by 1.6x–2.6x) |

Every single wrong control — including the archived Round-0 winning strategy and three full-featured competent Round-1 baselines (two using compiled C++ alternating-cycle SA) — fails with `reward = 0.0` across `5–10` distinct hidden families.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker` under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `48 / 48` checks passed, `oracle_verify_sec = 142.81s` (`verifier.timeout_sec / oracle_verify_sec = 600.0 / 142.81 = 4.20x >= 4.0x`), peak memory `156.2 MiB` (`<< 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `4 / 46` checks passed, `verify_sec = 2.58s`, peak memory `89.9 MiB`.

### Oracle Headroom Table (Pooled & Per-Regime)

| Scope | Block 0 (`full_bin_error`) | Block 1 (`length_drift`) | Block 2 (`next_depth_change`) | Block 3 (`support_uncertainty`) |
|---|---:|---:|---:|---:|
| **Pooled Ceiling (`CONTRACT.md`)** | `0.03590` | `0.03110` | `0.04500` | `0.02970` |
| **Oracle Pooled Mean** | `0.02983` | `0.02416` | `0.03679` | `0.02512` |
| **Oracle Pooled Headroom** | **`16.91%`** | **`22.30%`** | **`18.25%`** | **`15.41%`** |
| **Regime Ceiling (`CONTRACT.md`)** | `0.03710` | `0.03235` | `0.04650` | `0.03080` |
| Regime 0 (`balanced_uniform`) | `0.02941` (`20.72%`) | `0.02257` (`30.23%`) | `0.03575` (`23.12%`) | `0.02516` (`18.30%`) |
| Regime 1 (`strand_skew_uniform`) | `0.03062` (`17.48%`) | `0.02510` (`22.40%`) | `0.03729` (`19.80%`) | `0.02530` (`17.87%`) |
| Regime 2 (`balanced_strand_wave`) | `0.02946` (`20.60%`) | `0.02382` (`26.37%`) | `0.03650` (`21.51%`) | `0.02487` (`19.25%`) |
| Regime 3 (`strand_skew_burst`) | `0.02983` (`19.59%`) | `0.02516` (`22.23%`) | `0.03761` (`19.13%`) | `0.02516` (`18.31%`) |

All four binding pooled axes sit squarely inside the `15%–24%` fair headroom sweet spot (`15.41%–22.30%`), and all 16 per-regime axes exceed `17.48%` headroom.

---

## 5. Hygiene & Cleanup Confirmation

- Temporary Docker verification image `bmebench-b-bme-234-nucleicacids-consequmi-an-error-fr:verify` deleted (`docker rmi -f`); `0` orphaned containers remain.
- `tasks/bme-234-nucleicacids-consequmi-an-error-fr/tests/` contains only `ref_lev.cpp`, `test.sh`, `tiles.npz`, `verify.py`, and `workloads.py` (zero `__pycache__`, zero control scripts, zero provenance leaks).
