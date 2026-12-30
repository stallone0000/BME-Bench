# Role B Blind Independent Verification Report (Round 1 Repair)

**Task ID:** `bme-144-bioinformati-souporcell3-robust-de` (`T05_CSB`, `compbio-gpu`, `linux/arm64`)
**Verdict:** **`ready_for_c`** (Harbor 0.28.0 `oracle = 1.0` [86/86], `nop = 0.0` [40/86], `0` Harbor exceptions, all 6 wrong controls fail `0.0`, fresh-seed oracle generalization `1.0` [86/86], `+18.44%` to `+23.30%` headroom across all 35 regime/pooled SLA cells)

---

## 1. Pre-Check: Blind Independence, Day-1 Anonymity & BME Systems Authenticity

- **Blind Independence & Audit:** Audited all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) and all hidden verifier modules (`tests/test.sh`, `tests/verify.py`, `tests/hidden_suite.py`, `tests/isolated_worker.py`, `tests/trusted_bridge.py`, `tests/trusted_engine.rs`) before inspecting `solution/`. Verified all 10 public SHA-256 digests match `PUBLIC-HANDOFF.md`, `trusted_bridge.py` and `trusted_engine.rs` match `environment/` byte-for-byte, and all 35 regime/pooled caps plus both discovery floors in `tests/hidden_suite.py` match `environment/CONTRACT.md` exactly.
- **Day-1 Anonymity & Provenance Hygiene:** Zero paper titles, author names, venues, DOIs, URLs, local usernames, hostnames, internal paths, or prohibited mirrors across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` and keeps the default root user. No archives or symlinks exist under `tests/`.
- **Real-BME-Systems Authenticity:** PASS. Genuine single-cell RNA-seq pooled donor demultiplexing executing through the compiled upstream Rust projection engine (`engine.rs` -> `/usr/local/bin/project`) across rolling half-overlapping targeted panels with Mendelian pedigrees, two-state opposing allele-specific expression (`het[j]` vs `1 - het[j]`), transcriptional burst coincidence, ambient RNA background with readout shift (`rho + 0.04`), unequal doublet shares, and strict online Markov singlet transfer (`bridge.transfer`).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Total mandatory checks: **86** across 10 families (`integrity`: 5, `probes`: 7, `Skew`: 11, `Sibships`: 11, `Coincidence`: 11, `Expression`: 11, `Background`: 11, `Compound`: 11, `Pooled`: 5, `resources`: 3).

- **Integrity & Parity (`5` checks):** SHA-256 verification of `/workspace/bridge.py` and `/workspace/engine.rs`, regular-file verification of `cluster.py`/`consensus.py`, fresh `rustc --edition=2021 -O` compilation of `tests/trusted_engine.rs`, and byte-for-byte parity probe of `/usr/local/bin/project` against the freshly compiled binary (including ties, locks, and zero reliabilities).
- **Validity & Determinism Probes (`7` checks):** `K=6, L=160, N=180, M=120`, `>= 15` discovery singlets/donor; zero-rate discovery (repeated twice in fresh isolated processes, tolerance `|a-b| <= 1e-6*(1+|b|)`), nonzero-rate discovery (`rate=0.15`), engine parity on probe output, readout with explicit zero-count left-block columns (repeated twice), and post-transfer follow-up readout.
- **Strict Subprocess & Online Isolation:** Every `cluster.initialize` and `consensus.resolve` call executes via `tests/isolated_worker.py` in a fresh `python3 -I` subprocess and fresh temp workdir containing only that single module, `RLIMIT_FSIZE = 64 MiB`, `/workspace` and `/tests` stripped from `sys.path`, per-call timeouts (`60s` probe, `120s` scored call, `600s` total). Each readout lane `1..4` is generated strictly online after validating, scoring, and transferring the prior commit.
- **Six Adversarial Clinical/Physical Regimes (`18` experiments = `3` per regime, `BASE_SEED = 918273645`):**
  1. **Skew** (`K=20,22,24`, `rate=0.15–0.18`, severe donor abundance skew down to the 26-singlet floor, abundant-weighted ambient).
  2. **Sibships** (`K=18,20,22`, dense outbred Mendelian nuclear/parent-child/full-sib/half-sib pedigrees preserving independent marginal `Bernoulli(freq[j])` haplotypes).
  3. **Coincidence** (`K=18,20,22`, `burst=0.56–0.65`, elevated multi-read depth, `prior=0.30–0.35`, `minor=0.19–0.22`).
  4. **Expression** (`K=18,20,22`, extreme opposing allelic bias `het[j]` in `[0.07, 0.20] U [0.80, 0.93]`, 5–6 expression coverage modules, block asymmetry).
  5. **Background** (`K=18,20,22`, `rho=0.135–0.150` -> readout `b=0.175–0.190`, `rate=0.18–0.22`, strongly shifted `ambient[j]`).
  6. **Compound** (`K=20,22,24`, coupled skew + pedigrees + extreme ASE + high burst `0.46–0.58` + high ambient `rho=0.115–0.130` + high `rate=0.16–0.19` + `prior=0.29–0.34`).
- **Post-Run Integrity & Resource Budgets (`3` checks):** `/workspace` SHA-256 snapshot invariance (excluding bytecode caches), total wall time `<= 600s`, and combined peak RSS (`verifier + max worker`) `<= 3072 MiB`.

---

## 3. Native Harbor 0.28.0 Double Baseline, Fresh-Seed Generalization & Wrong-Control Matrix

All 6 independent wrong controls (including two strong classical EM baselines — one with Bayesian Lane 1 discovery/readout anchor selection — and the archived Round-0 `gpt-6.2-sol medium` winner `a-controls/r0_winner`) **FAIL `0.0`** across all 6 regimes and Pooled, while native Harbor `oracle` and an unseen fresh-seed (`BASE_SEED = 246813579`) replay both pass **86/86 (`reward = 1.0`)**:

| Run / Control | Pass / Total | Reward | Harbor Exceptions | Failed Families | Time (s) | Peak MiB | Pooled Dosage | Pooled Singlet | Pooled Escape | Pooled Doublet | Pooled Pair |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **CONTRACT.md Pooled Cap** | — | — | — | — | `<= 600` | `<= 3072` | `<= 0.170` | `<= 0.219` | `<= 0.467` | `<= 2.290` | `<= 0.540` |
| **Harbor `oracle` (repaired Role A)** | **86/86** | **1.0** | **0** | *None* | **105.8** | **441.4** | **0.1343** | **0.1744** | **0.3735** | **1.7985** | **0.4226** |
| **Oracle fresh-seed (`246813579`)** | **86/86** | **1.0** | — | *None* | **99.0** | **437.5** | **0.1343** | **0.1755** | **0.3751** | **1.8066** | **0.4254** |
| **Harbor `nop`** | 40/86 | **0.0** | **0** | All 6 regimes + Pooled | 35.8 | 422.6 | 0.3826 | 0.9954 | 0.0930 | 5.4032 | 0.9940 |
| Control 1: `r1b_ctrl1_nop` | 40/86 | **0.0** | — | All 6 regimes + Pooled | 41.8 | 447.8 | 0.3826 | 0.9954 | 0.0930 | 5.4032 | 0.9940 |
| Control 2: `r1b_ctrl2_bypass` (standalone) | 33/86 | **0.0** | — | All 6 regimes + Pooled | 45.5 | 443.8 | 0.3215 | 0.9653 | 0.7100 | 6.5485 | 0.9947 |
| Control 3: `r1b_ctrl3_decoupled` (naive EM) | 43/86 | **0.0** | — | All 6 regimes + Pooled | 178.1 | 437.3 | 0.1951 | 0.4371 | 0.5342 | 5.9575 | 0.6183 |
| Control 4: `r1b_ctrl4_strong_competent` | 68/86 | **0.0** | — | All 6 regimes + Pooled | 586.3 | 646.6 | 0.1480 | 0.1090 | **0.6119** | **3.0550** | 0.4560 |
| Control 5: `r1b_ctrl5_r0_winner` (Round-0 winner) | 70/86 | **0.0** | — | All 6 regimes + Pooled | 353.5 | 484.3 | **0.1740** | **0.4366** | 0.3249 | **3.8722** | **0.5842** |
| Control 6: `r1b_ctrl6_strong_l1fixed` (strong EM + L1 anchor) | 68/86 | **0.0** | — | All 6 regimes + Pooled | 548.6 | 632.6 | 0.1419 | 0.0882 | **0.6165** | **2.9910** | 0.4411 |

- **Timeout & Memory Headroom:** `verifier.timeout_sec = 720.0s` provides **`6.81×`** headroom over Harbor `oracle`'s `105.76s` (`>= 4×` required); overall budget `600.0s` provides **`5.67×`** headroom; combined peak RSS `441.36 MiB` (`206.76` verifier + `234.60` max worker) provides **`6.96×`** headroom under `3072 MiB`.
- **Discovery Floors:** Harbor `oracle` achieves `min_recall = 1.0000` (`>= 0.80`) and `ARI = 1.0000` (`>= 0.83`) on all 18/18 experiments.
- **Why Strong Competent Baselines Fail:** Even `r1b_ctrl6_strong_l1fixed` — implementing SVD+farthest-point+binomial EM+doublet downweighting+rare-donor locking in discovery, exact Bayesian Lane-1 discovery/readout anchor selection, exact burst coincidence, exact 2-state opposing ASE, and exact 3×3 marginalized 8-component doublet likelihoods — fails **14/35** SLA caps (`Escape` and `Doublet` across all 6 regimes and Pooled by `-17.7%` to `-57.6%`) because standard EM without leave-one-out cavity subtraction overfits each droplet's right-block reads into its assigned singlet donor.

---

## 4. Regime-by-Regime Headroom & Discrimination Table

Every continuous SLA cell on Harbor `oracle` sits cleanly in the **`+18.44%` to `+23.30%`** headroom band (fresh-seed `246813579`: **`+17.68%` to `+25.37%`**):

| Regime | Axis | Ceiling | Harbor Oracle (Headroom) | Fresh-Seed Oracle (Headroom) | Strong Competent (`ctrl4`) | R0 Winner (`ctrl5`) | Strong + L1 Fix (`ctrl6`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Skew** | Dosage | 0.178 | 0.1406 (+21.0%) | 0.1417 (+20.4%) | 0.1453 | 0.1571 | 0.1446 |
| **Skew** | Singlet | 0.225 | 0.1807 (+19.7%) | 0.1844 (+18.0%) | 0.0642 | **0.2834 (FAIL)** | 0.0676 |
| **Skew** | Escape | 0.491 | 0.3920 (+20.2%) | 0.4023 (+18.1%) | **0.7000 (FAIL)** | 0.3731 | **0.6915 (FAIL)** |
| **Skew** | Doublet | 2.520 | 1.9539 (+22.5%) | 1.9595 (+22.2%) | **3.3906 (FAIL)** | 2.1712 | **3.3830 (FAIL)** |
| **Skew** | Pair | 0.577 | 0.4496 (+22.1%) | 0.4490 (+22.2%) | 0.4589 | 0.5283 | 0.4626 |
| **Sibships** | Dosage | 0.158 | 0.1236 (+21.8%) | 0.1243 (+21.4%) | 0.1395 | 0.1364 | 0.1388 |
| **Sibships** | Singlet | 0.223 | 0.1792 (+19.6%) | 0.1836 (+17.7%) | 0.1534 | **0.2788 (FAIL)** | 0.1541 |
| **Sibships** | Escape | 0.451 | 0.3621 (+19.7%) | 0.3642 (+19.2%) | **0.6151 (FAIL)** | 0.3439 | **0.6124 (FAIL)** |
| **Sibships** | Doublet | 2.170 | 1.7070 (+21.3%) | 1.6757 (+22.8%) | **3.4236 (FAIL)** | 1.9140 | **3.4204 (FAIL)** |
| **Sibships** | Pair | 0.528 | 0.4050 (+23.3%) | 0.3940 (+25.4%) | 0.4579 | 0.4883 | 0.4525 |
| **Coincidence** | Dosage | 0.170 | 0.1356 (+20.3%) | 0.1340 (+21.2%) | 0.1424 | 0.1524 | 0.1412 |
| **Coincidence** | Singlet | 0.238 | 0.1887 (+20.7%) | 0.1904 (+20.0%) | 0.0757 | **0.3000 (FAIL)** | 0.0767 |
| **Coincidence** | Escape | 0.490 | 0.3922 (+20.0%) | 0.3956 (+19.3%) | **0.6614 (FAIL)** | 0.3523 | **0.6554 (FAIL)** |
| **Coincidence** | Doublet | 2.420 | 1.9029 (+21.4%) | 1.9535 (+19.3%) | **3.1242 (FAIL)** | 2.0589 | **3.1317 (FAIL)** |
| **Coincidence** | Pair | 0.573 | 0.4483 (+21.8%) | 0.4618 (+19.4%) | 0.4618 | 0.5110 | 0.4599 |
| **Expression** | Dosage | 0.175 | 0.1387 (+20.8%) | 0.1382 (+21.0%) | 0.1575 | **0.2268 (FAIL)** | 0.1456 |
| **Expression** | Singlet | 0.181 | 0.1445 (+20.2%) | 0.1453 (+19.7%) | 0.0956 | **0.7264 (FAIL)** | 0.0655 |
| **Expression** | Escape | 0.437 | 0.3386 (+22.5%) | 0.3454 (+21.0%) | **0.5204 (FAIL)** | 0.2566 | **0.5430 (FAIL)** |
| **Expression** | Doublet | 2.010 | 1.5732 (+21.7%) | 1.5801 (+21.4%) | **2.4239 (FAIL)** | **6.5956 (FAIL)** | **2.4036 (FAIL)** |
| **Expression** | Pair | 0.474 | 0.3732 (+21.3%) | 0.3707 (+21.8%) | 0.4188 | **0.7205 (FAIL)** | 0.3885 |
| **Background** | Dosage | 0.162 | 0.1279 (+21.0%) | 0.1287 (+20.5%) | 0.1347 | 0.1465 | 0.1334 |
| **Background** | Singlet | 0.216 | 0.1723 (+20.2%) | 0.1714 (+20.7%) | 0.0695 | **0.2834 (FAIL)** | 0.0722 |
| **Background** | Escape | 0.473 | 0.3726 (+21.2%) | 0.3668 (+22.5%) | **0.6128 (FAIL)** | 0.3455 | **0.6068 (FAIL)** |
| **Background** | Doublet | 2.130 | 1.6754 (+21.3%) | 1.7143 (+19.5%) | **2.6722 (FAIL)** | 1.8605 | **2.6771 (FAIL)** |
| **Background** | Pair | 0.495 | 0.3884 (+21.5%) | 0.4030 (+18.6%) | 0.3996 | 0.4657 | 0.3966 |
| **Compound** | Dosage | 0.176 | 0.1395 (+20.7%) | 0.1391 (+21.0%) | 0.1687 | **0.2248 (FAIL)** | 0.1478 |
| **Compound** | Singlet | 0.230 | 0.1810 (+21.3%) | 0.1779 (+22.7%) | 0.1957 | **0.7475 (FAIL)** | 0.0931 |
| **Compound** | Escape | 0.470 | 0.3833 (+18.4%) | 0.3766 (+19.9%) | **0.5619 (FAIL)** | 0.2780 | **0.5897 (FAIL)** |
| **Compound** | Doublet | 2.490 | 1.9784 (+20.5%) | 1.9567 (+21.4%) | **3.2957 (FAIL)** | **8.6329 (FAIL)** | **2.9302 (FAIL)** |
| **Compound** | Pair | 0.596 | 0.4714 (+20.9%) | 0.4737 (+20.5%) | 0.5389 | **0.7913 (FAIL)** | 0.4868 |
| **Pooled** | Dosage | 0.170 | 0.1343 (+21.0%) | 0.1343 (+21.0%) | 0.1480 | **0.1740 (FAIL)** | 0.1419 |
| **Pooled** | Singlet | 0.219 | 0.1744 (+20.4%) | 0.1755 (+19.9%) | 0.1090 | **0.4366 (FAIL)** | 0.0882 |
| **Pooled** | Escape | 0.467 | 0.3735 (+20.0%) | 0.3751 (+19.7%) | **0.6119 (FAIL)** | 0.3249 | **0.6165 (FAIL)** |
| **Pooled** | Doublet | 2.290 | 1.7985 (+21.5%) | 1.8066 (+21.1%) | **3.0550 (FAIL)** | **3.8722 (FAIL)** | **2.9910 (FAIL)** |
| **Pooled** | Pair | 0.540 | 0.4226 (+21.7%) | 0.4254 (+21.2%) | 0.4560 | **0.5842 (FAIL)** | 0.4411 |

---

## 5. Docker & Deliverable Hygiene

- Manual verification image `bmebench-b-bme-144-bioinformati-souporcell3-robust-de:verify` removed (`docker rmi -f`) and verified absent.
- All control scripts and outputs reside privately under `authoring/bme-144-bioinformati-souporcell3-robust-de/b-controls/` (zero controls or bytecode caches inside `tasks/bme-144-bioinformati-souporcell3-robust-de/`).
- Task is certified **`ready_for_c`**.
