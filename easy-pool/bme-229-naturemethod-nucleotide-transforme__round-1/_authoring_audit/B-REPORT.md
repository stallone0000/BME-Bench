# Role B Blind Independent Verification Report (Round 1)

**Task ID:** `bme-229-naturemethod-nucleotide-transforme` (`T05_CSB`, stack `compbio-gpu`)  
**Verdict:** `ready_for_c`  
**Independent Harbor 0.28.0 Baseline:** `oracle = 1.0` (`21/21`, `92.78s` verify / `106s` total, `0` exceptions), `nop = 0.0` (`5/21`, `16s` total, `0` exceptions)

---

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity

1. **Blind Design:** The complete hidden verifier (`tests/test.sh`, `tests/verify_driver.py`, `tests/replay_worker.py`, `tests/compiler_child.py`, `tests/hidden_regimes.py`, `tests/pristine/`) was designed and written strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before inspecting `solution/` or `A-REPORT.md`.
2. **SHA-256 & Day-1 Anonymity Audit:** All 8 public files match `PUBLIC-HANDOFF.md` SHA-256 checksums byte-for-byte. Regex scan confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` and keeps the default root user.
3. **Real-BME-Systems Authenticity:** The task operates directly inside the adapted upstream bidirectional 6-mer DNA encoder (`KmersTokenizer`, `MultiHeadAttention`, `SelfAttentionBlock`, `LMHead`, `Encoder`), requiring rolling 5-bank KV-cache compilation (`ids` + `bias`) across 4-epoch streaming masked reads with mandatory block-2 row reuse, irreversible eviction, admission budgets, 60 exact per-epoch nonlinear conservation laws, and 6 coupled fidelity axes. `CONTRACT.md` has zero ambiguity or contradiction.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- **3-Layer Process Isolation (Harbor 0.28.0 Main Container):**
  - `test.sh` (outer verifier, 600s Harbor cap, `timeout 580s` driver, `trap cleanup EXIT`, fallback JSON/reward guarantee).
  - `verify_driver.py` (580s cap): snapshots `/workspace` before/after, verifies byte-for-byte integrity of `model.py`, `tokenizers.py`, and `layers.py` outside `# BEGIN COMPILER .. # END COMPILER`, copies candidate and pristine modules to separate temporary directories, runs `replay_worker.py` (560s timeout), and emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
  - `replay_worker.py`: imports pristine modules only, spawns `compiler_child.py` in an empty isolated CWD with candidate `PYTHONPATH`, communicates over dedicated binary length-prefixed pipes (fd 1 duplicated for IPC and stdout redirected to stderr so candidate prints cannot corrupt IPC), owns all `History` transitions (`ids`, `retired`, `tokens`, `rows`, `error`), replays dense and deployed passes independently, enforces 10s clean child exit after EOF, and sums `worker_max_rss_kib + child_max_rss_kib < 3145728` KiB (3 GiB).
  - `compiler_child.py`: starts PyTorch at 1 thread with deterministic algorithms enabled before importing candidate `layers.py`, checks `@staticmethod`, snapshots inputs/model weights/history/module attributes/CWD around every call, verifies thread count `<= 2`, determinism still enabled, and strict dense CPU tensor return contract.

- **8 Independent Verification Families (21 Mandatory Checks):**
  1. `integrity_and_immutability` (3 checks): submission byte-for-byte & unique markers, workspace unmodified, isolated compiler startup.
  2. `smoke_and_interface` (1 check): exact `smoke.py` panel interface, execution rules, and finite pristine replay.
  3. `address_commitments` (1 check aggregating all 96 scored calls): 5 banks × 6 exact balance, `>= 2` distinct mask banks per masked view, `ids ∩ history.retired == ∅`, `<= 4` admissions/transition, `<= 9` admissions/scan.
  4. `per_epoch_conservation` (1 check aggregating all 96 scored calls): `|mean(E[0])| <= 1e-6` (`[18]`), `|mean(E[1:4])| <= 1e-6` (`[18]`), `|mean(A)| <= 1e-6` (`[2,3,4]`).
  5. `regime_fidelity_pooled` (6 checks): pooled mean across 6 regimes for State, Response, Occupancy, Readout, Cache, Drift.
  6. `regime_fidelity_worst` (6 checks): worst regime mean across 6 regimes for all 6 axes.
  7. `repeatability_and_statelessness` (1 check): 3 interleaved repeatability probes (epoch-0 + epoch-2 with history + epoch-3 with history after unrelated regimes), requiring identical `ids` and `max|Δbias| <= 1e-12`.
  8. `resource_and_lifecycle` (2 checks): combined peak RSS `< 3145728` KiB, clean compiler exit within 10s & worker `< 560s`.

- **6 Independent Non-Stationary Hidden Regimes (24 Scans, 96 Scored Calls, Fresh Seeds `71101..76607`):**
  - `R1_sliding_locus`: `dna_len=492..522`, `N=83..93`, gradual sliding mask windows + adjacent straddling interval boundary (`b1 == a2`).
  - `R2_hotspot_jump`: `dna_len=486..522`, `N=82..93`, abrupt hotspot reallocation across asymmetric regulatory domains.
  - `R3_bank_skew_overlap`: `dna_len=496..526`, `N=87..92`, bank-skewed high-overlap masks rotating primary banks each epoch.
  - `R4_fragmented_n_dense`: `dna_len=506..542`, `N=107..121`, N-fragmented high-token-count loci with double-adjacent straddling intervals.
  - `R5_oscillating_staleness`: `dna_len=486..522`, `N=82..93`, mask-unmask-remask toggling stressing mandatory block-2 KV reuse & Drift.
  - `R6_asymmetric_narrow_intervals`: `dna_len=504..540`, `N=90..101`, divergent per-view mask zones + narrow regulatory motifs.

---

## 3. Wrong-Control Discrimination Matrix (7 Independent Controls + Oracle)

All wrong-control scripts are stored privately in `authoring/bme-229-naturemethod-nucleotide-transforme/b-controls/r1/`. All 7 wrong controls scored **`0.0`**, including three strong-competent baselines and the archived Round-0 winning trajectory:

| Control | Description | Reward | Checks Passed | Conservation | Failed Families / Key Metrics |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 5/21 | N/A | Fails smoke, address, conservation, pooled (0/6), worst (0/6), repeatability |
| `ctrl2_standalone_bypass` | Modifies `SelfAttentionBlock.__call__` outside markers to bypass cache | **0.0** | 1/21 | N/A | Caught immediately by byte-for-byte `integrity_and_immutability` |
| `ctrl3_decoupled_static` | Valid 5-bank/2-mask-bank ids + zero bias | **0.0** | 9/21 | FAIL | Fails conservation, 5/6 pooled (State `0.2803`, Occ `0.0675`), 6/6 worst |
| `ctrl4a_strong_lbfgs_penalty` | Dense-attention ids + rolling swaps + L-BFGS + `5e4` conservation penalty | **0.0** | 8/21 | FAIL | Fails conservation, 6/6 pooled (State `0.2079`, Cache `0.1959`), 6/6 worst |
| `ctrl4b_strong_gn_conserved` | Dense-attention ids + L-BFGS + exact 60-constraint Gauss-Newton projection | **0.0** | 9/21 | **PASS (96/96)** | Passes conservation yet fails **6/6 pooled** and **6/6 worst** (State `0.2050`, Occ `0.0572`, Cache `0.1926`) |
| `ctrl4c_strong_adam_newton` | Myopic importance ids + 120-step Adam over all 6 fidelity terms & full vocab Gram + `jacrev`/`pinv` Newton projection | **0.0** | 11/21 | FAIL | Fails conservation, **4/6 pooled** (State `0.1516`, Occ `0.0505`, Readout `0.0946`, Cache `0.1390`), **5/6 worst** (State `0.1640`, Resp `0.1072`, Occ `0.0585`, Readout `0.1150`, Cache `0.1493`) |
| `ctrl5_r0_winner` | Archived Round-0 winning trajectory (`layers.py`) | **0.0** | 18/21 | FAIL | Fails 3 families: `address_commitments` (bank balance & transitions), `per_epoch_conservation`, `regime_fidelity_pooled` (Drift `0.14211 > 0.139`) |
| **Harbor `oracle`** | Role A `solution/solve.sh` | **1.0** | **21/21** | **PASS (`9.83e-10`)** | All 8 families pass cleanly (`0` failures) |
| **Harbor `nop`** | Native Harbor `nop` agent | **0.0** | 5/21 | N/A | Clean `0.0` baseline (`0` exceptions) |

---

## 4. Native Harbor 0.28.0 Oracle Runtime, Resources & Headroom Table

- **Oracle Verify Wall Time:** `92.78s` vs `verifier.timeout_sec = 600.0s` (**6.47× timeout headroom**, well above `>= 4×`).
- **Combined Peak RSS:** `worker 684,256 KiB + child 857,392 KiB = 1,541,648 KiB (1.47 GiB)` vs `3,145,728 KiB (3.00 GiB)` (**51.0% headroom**).
- **Compiler Clean Exit:** `0.343s` (exit code `0`) vs `10.0s` limit.
- **Max Per-Epoch Conservation Residual (96 calls):** intact `9.49e-10`, masked `9.83e-10`, occupancy `3.19e-10` (all `> 1000×` below `1e-6`).

| Scope | Axis | Contract Limit | Harbor Oracle | Strong Baseline (`ctrl4c`) | Oracle Headroom | Binding Regime |
|---|---|---:|---:|---:|---:|---|
| Pooled | State | 0.1390 | **0.11345** | 0.15163 (FAIL) | **+18.38%** | — |
| Pooled | Response | 0.0915 | **0.07694** | 0.08768 (PASS) | **+15.92%** | — |
| Pooled | Occupancy | 0.0495 | **0.03836** | 0.05045 (FAIL) | **+22.51%** | — |
| Pooled | Readout | 0.0940 | **0.07627** | 0.09463 (FAIL) | **+18.87%** | — |
| Pooled | Cache | 0.1250 | **0.10291** | 0.13898 (FAIL) | **+17.67%** | — |
| Pooled | Drift | 0.1390 | **0.10973** | 0.12387 (PASS) | **+21.06%** | — |
| Worst | State | 0.1510 | **0.12156** | 0.16403 (FAIL) | **+19.49%** | `R5_oscillating_staleness` |
| Worst | Response | 0.1000 | **0.08521** | 0.10723 (FAIL) | **+14.79%** | `R1_sliding_locus` |
| Worst | Occupancy | 0.0540 | **0.03990** | 0.05852 (FAIL) | **+26.11%** | `R5_oscillating_staleness` |
| Worst | Readout | 0.1070 | **0.09014** | 0.11496 (FAIL) | **+15.76%** | `R5_oscillating_staleness` |
| Worst | Cache | 0.1335 | **0.11003** | 0.14932 (FAIL) | **+17.58%** | `R6_asymmetric_narrow_intervals` |
| Worst | Drift | 0.1520 | **0.11936** | 0.13833 (PASS) | **+21.47%** | `R6_asymmetric_narrow_intervals` |

All 6 pooled axes sit squarely inside the `15.9%–22.5%` headroom band and worst-regime margins span `14.79%–26.11%` across completely fresh independent random encoders (`71101..76607`), with distinct regimes binding distinct axes. Temporary Docker image `bmebench-b-bme-229-naturemethod-nucleotide-transforme:verify` was removed cleanly with zero lingering containers.
