# Role B Blind Independent Verification Report — `bme-144-bioinformati-souporcell3-robust-de` (Round 2)

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before inspecting `solution/` or any private authoring reports, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `PUBLIC-HANDOFF.md` were audited:

- **SHA-256 integrity**: All 10 public snapshot digests match `PUBLIC-HANDOFF.md` exactly.
- **Day-1 anonymity & provenance hygiene**: Zero leaks of paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal shared paths, or prohibited mirrors across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Base image & user**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and retains default `root` user.
- **Real-BME-Systems authenticity**: Grounded directly in the compiled upstream Rust single-cell genotype demultiplexing engine (`engine.rs`: 3-pass log-binomial likelihood with temperature annealing, `q`-posterior weighting, locked profiles, and float32 count projection) coupled to a closed-loop 4-lane rolling split-library RNA capture assay with allelic bursting, ambient RNA contamination, latent opposing allelic expression states (`het` vs `1 - het`), Mendelian pedigrees (parent-child and sibships), partial-barcode 5-droplet unlinked split libraries with reversed `minor` / `1 - minor` doublet enrichment, and dosage-variance active-target transfer (`bridge.retain` / `bridge.transfer`).
- **Contract clarity**: Zero ambiguities, contradictions, or undocumented tie-breaks found in `CONTRACT.md`.

## 2. Independent Hidden Verifier Architecture

Implemented cleanly in `tasks/bme-144-bioinformati-souporcell3-robust-de/tests/` (`test.sh` + `verifier.py`, no `tests/Dockerfile`, offline deterministic execution, `trap cleanup EXIT`, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`):

- **Fresh Isolated Subprocess Execution**: Every `cluster.initialize` and `consensus.resolve` call runs in a fresh temporary working directory containing *only* the target module (`cluster.py` or `consensus.py`), with `/workspace` and `/tests` stripped from `sys.path`, `RLIMIT_FSIZE = 64 MiB`, strict per-call timeouts (`60s` probes, `120s` scored calls within `960s` main budget), and `os.wait4` exact per-worker `ru_maxrss` accounting (`verifier_peak_rss + max_worker_peak_rss <= 3072 MiB`).
- **Anti-Bypass & Engine Parity**: Verifies regular-file/no-symlink status for submitted modules, SHA-256 hashes of `bridge.py` and `engine.rs`, fresh `rustc --edition=2021 -O` compilation (`60s` timeout), byte-exact parity between `/usr/local/bin/project` and the freshly compiled binary (`30s` timeout each) on both an adversarial tie/lock/zero-reliability fixture and the zero-rate discovery probe, and workspace immutability (excluding `__pycache__`/`*.pyc`).

### 7 Distinct Hidden Test Families (`65` Total Mandatory Checks)

| Family | Cases | Description |
|---|---:|---|
| `integrity_and_parity` | 6 | Regular-file checks (`cluster.py`, `consensus.py`), SHA-256 (`bridge.py`, `engine.rs`), fresh Rust compile, adversarial tie/lock/zero-reliability byte-exact parity fixture |
| `validity_and_determinism_probes` | 7 | `K=6, L=160, N=180, M=120` (`>=15` singlets/donor): `rate=0` discovery + binary parity + fresh-process determinism (`<=1e-6`), `rate=0.15` discovery, readout with explicit zero counts/columns + fresh-process determinism, transferred-stats readout via `retain()` |
| `regime_skew` | 11 | 6 experiments + 5 caps: heavy discovery donor skew (`>=26` singlets floor, abundant donors up to ~300), high discovery `rate` (`0.15–0.22`), elevated `rho` (`0.08–0.14`), unrelated donors, 4 rolling lanes |
| `regime_sibships` | 11 | 6 experiments + 5 caps: multi-family Mendelian pedigrees (parent-child + full sibships sharing 50% alleles IBD), 4 rolling lanes |
| `regime_coincidence` | 11 | 6 experiments + 5 caps: smaller `K` (`16–19`) + high readout `prior` (`0.30–0.36`) driving frequent donor coincidence in 5-droplet partial-barcode groups, low `minor` (`0.17–0.205`), high `burst` (`0.50–0.65`), strong opposing `het` bias, 4 rolling lanes |
| `regime_compound` | 11 | 6 experiments + 5 caps: simultaneous heavy discovery skew + high `rate` (`0.14–0.22`) + Mendelian relatives + high `rho` (`0.09–0.15`) + strong opposing `het` + high `burst` (`0.47–0.65`) + elevated `prior` (`0.26–0.35`), 4 rolling lanes |
| `pooled_and_resources` | 8 | 5 pooled 24-experiment mean caps + workspace immutability + `960s` runtime budget + `3072 MiB` combined RSS budget |

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Both real native Harbor 0.28.0 runs completed with **0 exceptions**:

| Baseline | Harbor Reward | Passed / Total | Verifier Time | Timeout Ratio | Combined Peak RSS | Min Disc Recall | Min Disc ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **`1.0`** | **65 / 65** | **124.44 s** | **8.68×** (`1080s / 124.44s`) | **395.07 MiB** | **0.9839** (`>=0.80`) | **0.9976** (`>=0.83`) |
| **`nop`** | **`0.0`** | **21 / 65** | **22.39 s** | — | **365.28 MiB** | **0.0000** | **0.0000** |

### Oracle Error & Fair Headroom Table (All 25 Continuous SLAs)

| Group | Dosage (Cap / Headroom) | Singlet (Cap / Headroom) | Escape (Cap / Headroom) | Doublet (Cap / Headroom) | Pair (Cap / Headroom) |
|---|---:|---:|---:|---:|---:|
| **Skew** | `0.2019` (`0.2529`, **20.15%**) | `0.1412` (`0.1736`, **18.69%**) | `0.1754` (`0.2219`, **20.97%**) | `0.8479` (`1.0245`, **17.23%**) | `0.4248` (`0.5051`, **15.90%**) |
| **Sibships** | `0.1934` (`0.2564`, **24.56%**) | `0.2263` (`0.3082`, **26.56%**) | `0.1679` (`0.2155`, **22.10%**) | `0.9676` (`1.2688`, **23.74%**) | `0.4907` (`0.6278`, **21.84%**) |
| **Coincidence** | `0.1954` (`0.2494`, **21.63%**) | `0.1270` (`0.1801`, **29.46%**) | `0.1536` (`0.2265`, **32.21%**) | `0.7575` (`1.0097`, **24.98%**) | `0.3961` (`0.4997`, **20.72%**) |
| **Compound** | `0.1938` (`0.2651`, **26.90%**) | `0.1884` (`0.2517`, **25.15%**) | `0.1381` (`0.2050`, **32.62%**) | `0.8486` (`1.1760`, **27.84%**) | `0.4316` (`0.6026`, **28.38%**) |
| **Pooled** | `0.1962` (`0.2560`, **23.38%**) | `0.1707` (`0.2299`, **25.74%**) | `0.1587` (`0.2172`, **26.92%**) | `0.8554` (`1.1197`, **23.60%**) | `0.4358` (`0.5596`, **22.13%**) |

Every single one of the 25 continuous SLAs satisfies `>= 15%` fair oracle headroom (minimum headroom `15.90%` on `Skew Pair`, pooled binding axes `22.13%–23.60%`).

## 4. Independent Wrong-Control Discrimination Matrix

All private controls are stored under `authoring/bme-144-bioinformati-souporcell3-robust-de/b-controls/r2/` (never inside `tasks/`). Every control was evaluated against the exact frozen Round 2 verifier in isolated 2-CPU Docker runs (`OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=1`):

| Control | Description | Reward | Pass / Fail | Min Rec / ARI | Pooled Dosage | Pooled Singlet | Pooled Escape | Pooled Doublet | Pooled Pair | Failed Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`oracle`** | Reference solution (Harbor) | **1.0** | **65 / 0** | `0.984 / 0.998` | `0.1962` | `0.1707` | `0.1587` | `0.8554` | `0.4358` | None |
| **Ctrl 1: `nop`** | Untouched starter workspace (Harbor) | **0.0** | 21 / 44 | `0.000 / 0.000` | `0.3939` | `0.9950` | `0.0970` | `2.3059` | `0.9973` | All 4 regimes + Pooled (5 families) |
| **Ctrl 2a: `standalone_bypass`** | Ignores compiled projection counts & discovery weighting/locks | **0.0** | 16 / 49 | `0.000 / 0.388` | `0.3189` | `0.9675` | `0.7017` | `2.5357` | `0.9974` | All 4 regimes + Pooled (5 families) |
| **Ctrl 2b: `tamper_engine`** | Modifies `/workspace/engine.rs` | **0.0** | 6 / 59 | — | N/A | N/A | N/A | N/A | N/A | `integrity_and_parity` (`sha256_engine.rs`) + all downstream |
| **Ctrl 3: `decoupled_nomatch`** | Full oracle discovery + exact burst/het/cavity EM, omits 5×5 cross-library matching | **0.0** | 45 / 20 | `0.984 / 0.998` | `0.1980` | `0.3091` | `0.5429` | `1.8742` | `0.8650` | All 4 regimes + Pooled on 4 axes (Singlet, Escape, Doublet, Pair) |
| **Ctrl 4a: `strong_exactmatch_nobh`** | Strong competent: oracle discovery + exact 120-perm 5×5 matching + cavity EM, standard binomial & fixed het=0.5 | **0.0** | 45 / 20 | `0.984 / 0.998` | `0.2382` | `0.4984` | `0.2939` | `2.1809` | `0.7458` | All 4 regimes + Pooled on 4 axes (Singlet, Escape, Doublet, Pair) |
| **Ctrl 4b: `strong_hungarian_exactbh`** | Strong competent: full oracle discovery + exact burst + exact opposing `het`/`1-het` + cavity EM, hard 1-to-1 Hungarian 5×5 matching instead of 120-perm marginalization | **0.0** | 61 / 4 | `0.984 / 0.998` | `0.1966` | `0.1915` | `0.1691` | `1.3315` | `0.4652` | 4 distinct families (`Skew`, `Sibships`, `Coincidence`, `Pooled` Doublet) |
| **Ctrl 4c: `strong_naive_disc`** | Naive unweighted k-means discovery (`reliability=1, lock=0`) + full oracle readout | **0.0** | 21 / 44 | `0.000 / 0.388` | `0.2616` | `0.6078` | `0.2049` | `2.4379` | `0.8054` | All 4 regimes + Pooled (5 families) |
| **Ctrl 5: `r1_winner`** | Archived Round 1 `gpt-6.2-sol medium` winning strategy (`r1-archive/replay.sh`) | **0.0** | 45 / 20 | `0.984 / 0.998` | `0.1917` | `0.3055` | `0.5348` | `1.8539` | `0.8601` | All 4 regimes + Pooled on 4 axes (Singlet, Escape, Doublet, Pair) |

All **8 independent wrong controls** (including multiple `gpt-6.2-sol medium`-caliber strong competent baselines and the exact archived Round 1 winning solver) fail cleanly with `reward = 0.0`.

## 5. Hygiene & Verdict

- Temporary verification Docker image `bmebench-b-bme-144-bioinformati-souporcell3-robust-de:verify` removed; zero orphaned containers remain.
- `tasks/bme-144-bioinformati-souporcell3-robust-de/tests/` contains only `test.sh` and `verifier.py`, with zero provenance leaks and zero private controls.
- **Status**: `ready_for_c`.
