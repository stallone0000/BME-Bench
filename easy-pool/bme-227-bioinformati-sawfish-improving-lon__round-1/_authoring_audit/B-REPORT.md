# Role B Independent Blind Verifier Report — `bme-227-bioinformati-sawfish-improving-lon` (Round 1)

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blind Protocol**: Designed, calibrated, implemented, and froze the entire hidden verifier (`tests/manifest.sha256`, `tests/probe.cpp`, `tests/verifier.cpp`, `tests/run_verify.py`, `tests/test.sh`) strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before inspecting `solution/`.
- **SHA-256 & Day-1 Anonymity Audit**:
  - All 16 public files matched the `PUBLIC-HANDOFF.md` SHA-256 manifest verbatim.
  - Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, mirror URLs, or shared storage paths found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64` and keeps the default root user required by Harbor.
- **Real-BME-Systems Authenticity**:
  - Authentic C++17 extension of the upstream `spoa::Graph` partial-order alignment sequence graph engine (`src/graph.cpp`, integrated with `spoa::AlignmentEngine` in `main.cpp`).
  - Jointly couples breakpoint junction sequence error inference (`alias`, `anchor`, single-base `gap` indel, `substitution`), interval copy-number Poisson depth (`change in {-1, +1}`, `exposure`, `leakage`), shared Markov phase-scaffold orientations `Z(s, i)` with `flip(s, i)`, allele-specific molecule capture bias (`retention`), chimeric `split` molecules with last-site phase `tag`/`tag_error`, and 4-member nuclear family Mendelian transmission `(A, B, C, D, u, v)`.
- **Contract Clarity**: `CONTRACT.md` specifies the complete generative process, exact stage isolation (`Graph::Evidence` -> `Graph::Resolve`), hard invariants, exact binary64 scoring formulas, and execution limits with zero contradictions or hidden traps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- **Harbor 0.28.0 Main-Container Architecture**: No separate `tests/Dockerfile`; `/tests/test.sh` runs inside the `main` container after the agent exits, compiles `/tests/verifier.cpp` and `/tests/probe.cpp` freshly, executes the candidate cleanly in an isolated sandbox containing only `./caller` with `RLIMIT_AS=1400 MiB`, `RLIMIT_FSIZE=96 MiB`, and 2 CPU threads (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`), cleans up temporary files via `finally`, and always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **8 Hidden Verifier Families (32 Mandatory Checks)**:
  1. `integrity_and_build` (4 checks): regular-file & SHA-256 verification of all 8 frozen files, byte-exact 17,626-byte prefix verification of `src/graph.cpp` through `// BEGIN EXTENSION\n`, static check for forbidden process/file/network calls in the extension suffix, and clean isolated rebuild under 80 s timeout.
  2. `stage_isolation_and_graph_probe` (4 checks): compiled C++17 unit probe against the candidate's `src/graph.cpp` testing direct `Graph::Resolve` invocation **without prior `Graph::Evidence`** (blocks global/static side-channel smuggling), empty `noise` handling, SNP + `alias` inversion sensitivity, and `+k`/`-k` `anchor` + 1-bp deletion sensitivity on `spoa::Graph`.
  3. `boundary_and_determinism` (3 checks): 24 valid adversarial boundary blocks (`n=3/16`, `m=1/240`, `L=4/128`, `sub=0/1`, `gap=0/1`, `alias=0/0.5/1`, `exposure=0/8`, `leakage=0/0.5`, `flip=0/0.5`, `retention=0.03/2.0`, `split=0/1`, `tag_error=0/0.5`, `f=0.001/0.999`, identical parental chromosomes, skip-2 `(i, i+2)` only, all `k=3`) executed **twice** (60 s timeout each) checking exact schema, all hard invariants, and **byte-identical replay**.
  4. `regime_g1_capture_dropout` (4 checks): 4,000 blocks stressing severe deletion capture dropout (`retention in [0.03, 0.09]`) and copy-number depth coupling (`GErr <= 0.11950`, `GBrier <= 0.16900`, `Path <= 0.06880`, `Cis <= 0.04255`).
  5. `regime_g2_chimera_phase_switch` (4 checks): 4,000 blocks stressing high chimeric `split` (`[0.31, 0.55]`) and frequent phase-scaffold switching (`flip in [0.031, 0.096]`) (`GErr <= 0.09230`, `GBrier <= 0.13220`, `Path <= 0.05510`, `Cis <= 0.03960`).
  6. `regime_g3_noisy_clipped_junctions` (4 checks): 4,000 blocks stressing short anchored clips (`72%` anchored), high `alias` (`[0.12, 0.26]`), `gap` (`[0.20, 0.42]`), and `substitution` (`[0.075, 0.18]`) with tight phase linkage (`GErr <= 0.11240`, `GBrier <= 0.15860`, `Path <= 0.06260`, `Cis <= 0.03045`).
  7. `regime_g4_asymmetric_pedigree` (4 checks): 4,000 blocks stressing asymmetric per-sample coverage (`62%` blocks downweight 1–2 family members), high `leakage` (`[0.14, 0.32]`), elevated `split` (`[0.24, 0.46]`), and `flip` (`[0.044, 0.150]`) (`GErr <= 0.10700`, `GBrier <= 0.15200`, `Path <= 0.06390`, `Cis <= 0.04625`).
  8. `pooled_sla_and_execution` (5 checks): 16,000 shuffled blocks in one process within 470 s, `<= 1,400 MiB` AS, `<= 96 MiB` output file (`~48 MiB`), 100% hard invariants across all 16,000 lines, and all 4 pooled SLAs (`GErr <= 0.10620`, `GBrier <= 0.15050`, `Path <= 0.06165`, `Cis <= 0.03920`).

---

## 3. Discrimination Control Matrix (Full 16,000-Block Frozen Verifier)
All private control sources and JSON results are stored under `authoring/bme-227-bioinformati-sawfish-improving-lon/b-controls/r1/` (never inside `tasks/`).

| Control / Solver | Description | Pass / Total | Pooled GErr | Pooled GBrier | Pooled Path | Pooled Cis | Reward |
|---|---|---:|---:|---:|---:|---:|---:|
| 1. `nop` (Harbor & local) | Untouched starter workspace | 9 / 32 | 0.68234 | 0.64121 | 0.44855 | 0.25000 | **0.0** |
| 2. `standalone_bypass` | Static global smuggling; returns uniform `{0.5,0.5}` in `Evidence` | 9 / 32 | 0.68234 | 0.60599 | 0.44855 | 0.25000 | **0.0** |
| 3. `decoupled_static` | Per-site/per-sample caller with total depth; ignores `retention`, `split`, `Z`, pedigree | 12 / 32 | 0.37252 | 0.36080 | 0.25325 | 0.25000 | **0.0** |
| 4. `strong_2step` | Competent bug-free 2-step classical solver (exact `Evidence`, per-site Mendelian genotyping with depth+`retention`, classical pairwise phasing) | 12 / 32 | 0.13847 | 0.18780 | 0.10454 | 0.16121 | **0.0** |
| 5. `r0_winning_strategy` | Archived Round 0 winning exact-pedigree strategy (`r0-backup/model.inc` + `resolve.inc`) | 12 / 32 | 0.26588 | 0.36889 | 0.15936 | 0.15391 | **0.0** |
| 6. `strong_no_z_phase` | Full exact pedigree+`retention`+`split`+depth+`Evidence`, ONLY ignores cross-site `Z` (`flip=0.5`) | 20 / 32 | 0.10512 | 0.14722 | 0.06908 | 0.06485 | **0.0** |
| 7. `strong_no_retention` | Full exact pedigree+`Z`+`split`+depth+`Evidence`, ONLY ignores `retention` | 16 / 32 | 0.12377 | 0.17584 | 0.07098 | 0.04747 | **0.0** |
| 8. `strong_no_split` | Full exact pedigree+`Z`+`retention`+depth+`Evidence`, ONLY ignores `split` (fails `g2_cis` `-15.75%`, `g4_cis` `-7.76%`) | 30 / 32 | 0.09419 | 0.13419 | 0.05463 | 0.03895 | **0.0** |
| Blind Exact Bayes (`ref_bayes`) | Role B independent exact Bayes solver built strictly from `CONTRACT.md` | **32 / 32** | 0.08544 | 0.12128 | 0.04931 | 0.03121 | **1.0** |
| **Harbor `oracle`** | Role A `solution/solve.sh` via native `harbor run -e docker -a oracle` | **32 / 32** | **0.08539** | **0.12152** | **0.04973** | **0.03172** | **1.0** |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table
- **Harbor `oracle`**: `reward = 1.0`, `32/32` checks passed, `0` Harbor exceptions, total job runtime `46 s`, verifier runtime **`27.95 s`** (`build=4.31 s`, `verifier_compile=1.44 s`, `boundary_x2=0.10 s`, `gen_scored=1.92 s`, `scored_run=19.67 s`, `eval_scored=0.52 s`). Timeout margin: `600.0 s / 27.95 s = 21.5x` (`>= 4x` required).
- **Harbor `nop`**: `reward = 0.0`, `9/32` checks passed (`23` failed), `0` Harbor exceptions, total job runtime `29 s`.

| Metric | Harbor Oracle | Blind `ref_bayes` | Contract Limit | Oracle Headroom | Status |
|---|---:|---:|---:|---:|---|
| Pooled GErr | 0.08539 | 0.08544 | 0.10620 | **+19.59%** | PASS |
| Pooled GBrier | 0.12152 | 0.12128 | 0.15050 | **+19.26%** | PASS |
| Pooled Path | 0.04973 | 0.04931 | 0.06165 | **+19.34%** | PASS |
| Pooled Cis | 0.03172 | 0.03121 | 0.03920 | **+19.09%** | PASS |
| Group 1 GErr | 0.09957 | 0.09961 | 0.11950 | **+16.67%** | PASS |
| Group 1 GBrier | 0.14036 | 0.14006 | 0.16900 | **+16.95%** | PASS |
| Group 1 Path | 0.05753 | 0.05712 | 0.06880 | **+16.39%** | PASS |
| Group 1 Cis | 0.03543 | 0.03480 | 0.04255 | **+16.74%** | PASS |
| Group 2 GErr | 0.06950 | 0.06905 | 0.09230 | **+24.70%** | PASS |
| Group 2 GBrier | 0.10012 | 0.09989 | 0.13220 | **+24.27%** | PASS |
| Group 2 Path | 0.04159 | 0.04061 | 0.05510 | **+24.52%** | PASS |
| Group 2 Cis | 0.02992 | 0.02936 | 0.03960 | **+24.44%** | PASS |
| Group 3 GErr | 0.09022 | 0.09069 | 0.11240 | **+19.74%** | PASS |
| Group 3 GBrier | 0.12940 | 0.12915 | 0.15860 | **+18.41%** | PASS |
| Group 3 Path | 0.04934 | 0.04959 | 0.06260 | **+21.19%** | PASS |
| Group 3 Cis | 0.02309 | 0.02276 | 0.03045 | **+24.16%** | PASS |
| Group 4 GErr | 0.08234 | 0.08249 | 0.10700 | **+23.05%** | PASS |
| Group 4 GBrier | 0.11629 | 0.11612 | 0.15200 | **+23.49%** | PASS |
| Group 4 Path | 0.05050 | 0.04994 | 0.06390 | **+20.98%** | PASS |
| Group 4 Cis | 0.03857 | 0.03807 | 0.04625 | **+16.60%** | PASS |

All 20 continuous SLAs sit strictly above `>= 15%` oracle headroom (`+16.39%` minimum, `+19.09%–19.59%` on Pooled), all 8 wrong controls (including `strong_2step`, the archived Round 0 winning strategy, and surgical single-mechanism ablations) fail `0.0`, and temporary Docker verification image `bmebench-b-bme-227-bioinformati-sawfish-improving-lon:verify` has been removed cleanly. Status: **`ready_for_c`**.
