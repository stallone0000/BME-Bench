# Role B Independent Verification Report — `bme-227-bioinformati-sawfish-improving-lon` (Round 2)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: All hidden verifier code (`tests/test.sh`, `tests/verify_b.py`, `tests/probe_driver.cpp`, `tests/hidden_bench.cpp`) and calibration regimes were designed, implemented, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Public Handoff Digests**: All 16 file SHA-256 digests in `PUBLIC-HANDOFF.md` verified exact byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Regex scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero leaks of paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64` with default root user (required by Harbor Codex), offline execution (`allow_internet = false`), and `cpus = 2`, `memory_mb = 4096`.
- **Real-BME-Systems Authenticity**: Extends the compiled C++17 `spoa` partial-order alignment (POA) sequence graph library (`spoa::Graph`, `spoa::AlignmentEngine`, `spoa::SisdAlignmentEngine`) for joint family structural variant calling, haplotype phasing, and serial 3-visit mosaic copy-neutral LOH (`cnLOH`) inference. `Graph::Evidence` must traverse the populated POA DAG directly (no sequence strings are passed), and `Graph::Resolve` must jointly couple pedigree inheritance, breakpoint-spanning molecules (`k = 1..3`, split chimerism, retention bias, haplotype tags), shared phase-switch scaffold `Z(s,i)`, Poisson haplotype-binned copy depth across 3 serial visits, and terminal mosaic replacement `(K, R, T)`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-227-bioinformati-sawfish-improving-lon/tests/`)

| File | Purpose |
|---|---|
| `tests/test.sh` | Harbor main-container entrypoint (`chmod +x`), `trap cleanup EXIT`, sets 2-thread CPU caps, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` on all exit paths. |
| `tests/verify_b.py` | Orchestrator across 8 hidden families (54 checks): byte-exact immutable file & `graph.cpp` prefix verification, C++ comment/string-aware lexical scan for all 17 forbidden identifiers/calls, fresh isolated build (ignoring any pre-built binary), resource-limited subprocess runner (`RLIMIT_AS=1400 MiB`, `RLIMIT_FSIZE=192 MiB`, per-stage timeouts), and structured JSON/reward reporting. |
| `tests/probe_driver.cpp` | Independent isolated C++17 unit probe executing `Graph::Resolve` *before* any `Graph::Evidence` call (verifying direct support-pair resolution for genotype 0 & 2, hard invariants, and stateless determinism) plus all `Graph::Evidence` diagnostic probes (empty noise, 8bp 1-sub exact reads, `alias=0.98` inversion, `AAAACCCCGGGG`/`TTTTCCCCGGGG` left-5, right-8 shared, and deleted-A gap=0.30, plus stateless determinism). |
| `tests/hidden_bench.cpp` | Independent C++17 workload generator and exact binary64 scorer: generates 24 adversarial boundary blocks (`n=3..16`, `m=1..240`, `L=4..128`, extreme exposure/leakage/flip/retention/split/tag_error/alias/gap/sub/anchors/visits) and 20,000 deterministically shuffled scored blocks (5,000 per hidden acquisition group) with zero-tolerance SLA evaluation and full per-block conservation/monotonicity/probability invariant validation. |

### Eight Hidden Verification Families (54 Total Checks)
1. **`source_integrity_and_build` (5 checks)**: Regular-file & SHA-256 check on all 8 immutable workspace files; byte-exact `src/graph.cpp` prefix check through `// BEGIN EXTENSION`; comment/string/raw-string-stripped lexical scan rejecting `ifstream`, `ofstream`, `fstream`, `system`, `popen`, `execv`, `execvp`, `execve`, `execl`, `execlp`, `execle`, `fork`, `socket`, `connect`, `fopen`, `freopen`, `openat`; clean isolated `./build.sh` (80 s timeout) and `method_probe` build (80 s timeout).
2. **`isolated_method_probes` (13 checks)**: Direct `Graph::Resolve` before `Evidence`, `Graph::Evidence` sequence/alias/anchor/indel probes, POA graph traversal, and stateless determinism (30 s timeout, `RLIMIT_AS=1400 MiB`).
3. **`boundary_and_determinism` (4 checks)**: 24 boundary blocks executed twice in two separate isolated directories containing only `./caller` (60 s each, `RLIMIT_AS=1400 MiB`, `RLIMIT_FSIZE=192 MiB`), verifying zero stderr, all hard invariants, and exact byte-for-byte SHA-256 replay identity.
4. **`hidden_group_1_retention_mosaic` (6 checks)**: 5,000 blocks — strong DEL/DUP retention bias (`0.10..0.55` / `1.15..1.85`), low-moderate depth exposure (`0.65..1.50`), moderate-high leakage (`0.09..0.23`), moderate reads (`40..54`) and intact spanning molecules.
5. **`hidden_group_2_balanced_coupled` (6 checks)**: 5,000 blocks — balanced high-resolution multi-assay coupling (`m=44..59`, `exp=1.10..2.35`, child-2 serial depth `1.72x`), moderate phase switches (`0.044..0.160`), split chimerism (`0.040..0.145`), and tag noise (`0.040..0.138`).
6. **`hidden_group_3_serial_depth_scaffold` (6 checks)**: 5,000 blocks — strong serial 3-visit depth (`1.40..2.85`, child-2 `1.72x`), tightly locked phase scaffold (`flip=0.006..0.038`, `leakage=0.015..0.068`), and sparser high-alias reads (`m=37..50`, `alias=0.072..0.185`).
7. **`hidden_group_4_chimeric_switch_clip` (6 checks)**: 5,000 blocks — severe phase switching (`flip=0.072..0.220`), high split chimerism (`0.070..0.210`), noisy haplotype tags (`0.050..0.180`), heavy anchor clipping (`36%`), and moderate-high reads (`53..70`).
8. **`pooled_sla_and_invariants_budget` (8 checks)**: Single 20,000-block shuffled invocation in an isolated binary-only directory (300 s timeout, `RLIMIT_AS=1400 MiB`, `RLIMIT_FSIZE=192 MiB`), all 20,000 lines checked for all hard invariants (`sum(P)<=1+1e-6`, `|Q[j]|<=P[j]+1e-6`, `sum(|Q|)<=G_het+1e-6`, monotone `P[j]`, valid normalized `genotype`/`cis`), plus all 6 pooled SLA limits.

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls)

All control implementations are stored privately in `authoring/bme-227-bioinformati-sawfish-improving-lon/b-controls/r2/` (never inside `tasks/`) and evaluated directly through `/tests/test.sh` inside Docker (`--rm --cpus=2`).

| Control | Description | Pass / Total | Failed Families | Pooled GErr | Pooled GBrier | Pooled Path | Pooled Cis | Pooled Tract | Pooled Shift | Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nop` | Untouched starter workspace | 15 / 54 | 6 / 8 | 0.734703 | 0.640817 | 0.500519 | 0.250000 | 0.938974 | 0.028407 | **0.0** |
| `standalone_bypass` | Hardcoded bypass + forbidden `fopen` call | 2 / 42 | 8 / 8 | skipped | skipped | skipped | skipped | skipped | skipped | **0.0** |
| `decoupled_static` | Exact POA `Evidence`, per-site read-only genotypes, static `cis=0.5`, `mosaic=0` | 24 / 54 | 5 / 8 | 0.389081 | 0.351731 | 0.260599 | 0.250000 | 0.938974 | 0.028407 | **0.0** |
| `strong_competent_baseline` | Exact POA `Evidence`, per-site Mendelian + depth + tag marginalization, read-backed pairwise phasing, Stage-2 3-visit mosaic `Z`-HMM | 25 / 54 | 5 / 8 | 0.156088 | 0.216507 | 0.118665 | 0.190109 | 0.223316 | 0.013442 | **0.0** |
| `r1_winner_germline_exact` | Archived Round-1 winning strategy: exact joint germline pedigree + span-2 + shared `Z` phase-switch HMM, ignoring serial mosaic `(K,R,T)` | 30 / 54 | 5 / 8 | 0.114258 | 0.161774 | 0.065147 | 0.042870 | 0.938974 | 0.028407 | **0.0** |
| `strong_r1_plus_stage2_mosaic` | Exact Round-1 joint germline+phasing HMM + decoupled Stage-2 3-visit mosaic cnLOH `Z`-HMM | 30 / 54 | 5 / 8 | 0.114258 | 0.161774 | 0.065147 | 0.042870 | 0.342211 | 0.012091 | **0.0** |
| **CONTRACT.md Pooled Ceiling** | — | — | — | **0.103828** | **0.147513** | **0.059786** | **0.034481** | **0.217329** | **0.008674** | — |

Key finding: Even `strong_r1_plus_stage2_mosaic` — combining the exact Round-1 germline+phasing joint HMM with a full 3-visit serial mosaic `Z`-HMM in Stage 2 — fails **all 6 pooled SLA axes** and **all 4 hidden groups** (`reward = 0.0`), because decoupling serial mosaic cnLOH from germline calling corrupts both germline genotypes/phasing (under high late-visit clone fractions `rho = 0.92–0.97`) and mosaic tract/shift inference.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

### Execution Summary
- **Harbor `oracle`**: `reward.txt = 1.0`, `54 / 54` passed, `0` exceptions, total verifier runtime **`38.47 s`** (`verifier.timeout_sec = 600.0 s` = **`15.6×`** oracle verify time, well above `>= 4×`).
  - Clean caller build: `4.47 s` (`<= 80 s`)
  - Clean probe build: `4.22 s` (`<= 80 s`)
  - Boundary 24-block runs (x2): `0.05 s`, `0.05 s` (`<= 60 s`, byte-identical SHA-256)
  - Scored 20,000-block run: `24.90 s` (`<= 300 s`), output size `22.58 MiB` (`<= 192 MiB`), `0` invariant failures
- **Harbor `nop`**: `reward.txt = 0.0`, `15 / 54` passed, `0` exceptions, verifier runtime **`16.20 s`**.

### Oracle Continuous SLA Headroom Table (All 30 Axes)

| Group | Metric | Oracle Value | Contract Limit | Headroom | Status |
|---|---|---:|---:|---:|---|
| Pooled | GErr | 0.082942 | 0.103828 | 20.12% | PASS |
| Pooled | GBrier | 0.118648 | 0.147513 | 19.57% | PASS |
| Pooled | Path | 0.046341 | 0.059786 | 22.49% | PASS |
| Pooled | Cis | 0.024529 | 0.034481 | 28.86% | PASS |
| Pooled | Tract | 0.165962 | 0.217329 | 23.64% | PASS |
| Pooled | Shift | 0.006213 | 0.008674 | 28.37% | PASS |
| Group 1 | GErr | 0.098740 | 0.121259 | 18.57% | PASS |
| Group 1 | GBrier | 0.140023 | 0.171431 | 18.32% | PASS |
| Group 1 | Path | 0.054702 | 0.068809 | 20.50% | PASS |
| Group 1 | Cis | 0.027968 | 0.036975 | 24.36% | PASS |
| Group 1 | Tract | 0.240918 | 0.298768 | 19.36% | PASS |
| Group 1 | Shift | 0.008497 | 0.010501 | 19.08% | PASS |
| Group 2 | GErr | 0.070027 | 0.087693 | 20.14% | PASS |
| Group 2 | GBrier | 0.100576 | 0.126156 | 20.28% | PASS |
| Group 2 | Path | 0.039800 | 0.051844 | 23.23% | PASS |
| Group 2 | Cis | 0.022300 | 0.033427 | 33.29% | PASS |
| Group 2 | Tract | 0.125160 | 0.179724 | 30.36% | PASS |
| Group 2 | Shift | 0.004889 | 0.007488 | 34.71% | PASS |
| Group 3 | GErr | 0.081071 | 0.107528 | 24.60% | PASS |
| Group 3 | GBrier | 0.116774 | 0.153754 | 24.05% | PASS |
| Group 3 | Path | 0.043398 | 0.058507 | 25.82% | PASS |
| Group 3 | Cis | 0.015736 | 0.025336 | 37.89% | PASS |
| Group 3 | Tract | 0.086713 | 0.128769 | 32.66% | PASS |
| Group 3 | Shift | 0.004212 | 0.007049 | 40.24% | PASS |
| Group 4 | GErr | 0.081911 | 0.106550 | 23.12% | PASS |
| Group 4 | GBrier | 0.117188 | 0.149677 | 21.71% | PASS |
| Group 4 | Path | 0.047460 | 0.064433 | 26.34% | PASS |
| Group 4 | Cis | 0.032225 | 0.044741 | 27.97% | PASS |
| Group 4 | Tract | 0.211178 | 0.278224 | 24.10% | PASS |
| Group 4 | Shift | 0.007257 | 0.010304 | 29.57% | PASS |

- **Minimum oracle headroom across all 30 continuous SLA axes**: **`18.32%`** (`group1_GBrier`), well above the `>= 15%` fair-headroom floor.
- **Docker hygiene**: Temporary verification image `bmebench-b-bme-227-bioinformati-sawfish-improving-lon:verify` removed; zero orphaned containers remain.

## 5. Verdict
`ready_for_c` — Task passes all Day-1 anonymity, real-BME-systems authenticity, 8-family blind hidden verification, 6-control discrimination (including Round-1 winner & R1+Stage-2-mosaic controls), and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` checks.
