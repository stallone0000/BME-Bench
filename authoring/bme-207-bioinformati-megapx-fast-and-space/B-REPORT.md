# Role B · Round 2 Independent Blind Verifier Report (`bme-207-bioinformati-megapx-fast-and-space`)

## 1. Pre-Check & Authenticity Audit (Blind Phase)

All agent-visible artifacts (`instruction.md`, `task.toml`, `environment/**`, and `authoring/.../PUBLIC-HANDOFF.md`) were inspected prior to reading `solution/`:

- **SHA-256 Integrity**: All 11 public files match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Grep/content audit across `instruction.md`, `task.toml`, and `environment/**` found zero paper titles, authors, venues, DOIs, URLs, upstream repo names, local usernames, hostnames, or internal paths. Upstream MIT license is preserved strictly in `tests/NOTICE` (outside the public image).
- **Base Image & Root User**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64` and retains default `root` user (Harbor Codex compatible).
- **Real-BME-Systems Authenticity**: Verified authentic C++20 proteomics de novo peptide screening engine (`Mutate`, `AminoAcidsProcessing`, BLOSUM62 `src/scores`, `Filter`, `HIBF::buildSingleIBF`, `HIBF::partition`, `HIBF::multiIndexing`) with multi-epoch cohort releases, 3-channel panel striping, immutable retention/quarantine accounting, and six coupled quantitative budgets.
- **Contract Clarity**: `environment/CONTRACT.md` is unambiguous across stream framing, exact integer thresholding (`100*C[q,b] >= D*y`), exact reference cover, duplicate-image prohibition, channel retention (`U`, `V`, `G`, `H`), and exact decimal limits.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Designed independently from `CONTRACT.md` for Harbor 0.28.0 main-container execution (no `tests/Dockerfile`, offline `allow_internet = false`, `trap cleanup EXIT`, no custom Landlock/seccomp):

- `tests/test.sh`: Harbor entrypoint ensuring `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 61/61 mandatory checks pass, else `0.0`) are always written cleanly.
- `tests/grade.py`: Orchestrator computing exact rational (`fractions.Fraction`) epoch reductions, per-regime limits, and 6-regime arithmetic means without floating-point rounding.
- `tests/canonical/`: Canonical copies of `engine.hpp`, `main.cpp`, `scores`, and `sha256sums.txt` used both to verify workspace immutability and to perform clean isolated compilation (`g++ -O3 -std=c++20 -Isrc src/main.cpp -o screen`, 100 s timeout, 2304 MiB `RLIMIT_AS`).
- `tests/engine_instrumented.hpp` & `tests/direct_test.cpp`: Direct member & anti-bypass C++20 harness run unprivileged (`nobody`, 2304 MiB `RLIMIT_AS`, 100 s timeout) that:
  - Independently validates `Mutate::mutateSingleSequenceHashes` across `L in {0, 2, 3, 4, 5}`, short `<5` proteins, `*` boundaries, duplicates, leading-zero `AAAAA`, max-key `YYYYY`, and `I`/`L` distinction.
  - Instruments `HIBF::buildSingleIBF` to verify **exact 1:1 panel invocation** (no extra/skipped builds) on externally constructed multi-panel layouts, **injects extra collision bits** into returned `Filter`s to prove `R[q,b]` reflects filter probes while `A[q,b]` remains exact, verifies multi-lane same-bin position deduplication, repeated/overlapping query windows, and exact integer boundaries (`100*C >= D*y`).
  - Validates `HIBF::partition` exact cover and cold-start determinism on fresh `HIBF` instances.
- `tests/stream_auditor.cpp`: Fast C++20 lockstep interactive stream driver & exact auditor running the candidate binary as unprivileged `nobody` in a read-only (`0555`) directory with `RLIMIT_AS = 2304 MiB`, `384 MiB` stdout cap, and `100 s` wall timeout. Enforces strict interactive lockstep (layout read and exact cover verified over all `B * 3,200,000` `(b, x)` pairs BEFORE queries are sent; results verified BEFORE next revision is sent), forbids duplicate panel images within an epoch, enforces `sum P[p] <= 800,000,000` bits, rebuilds every panel `Filter` independently, checks every `R[q,b] + 256*A[q,b]` cell and row/column sum, and computes exact integer numerators/denominators for all 6 costs plus layout/stdout SHA-256 hashes.
- `tests/workloads.py`: Deterministic fixed-seed synthetic proteomics generator covering 11 hidden test families (61 total mandatory checks):
  1. `integrity_and_build` (3 checks)
  2. `direct_member_antibypass` (5 checks)
  3. `correctness_edge_and_withdrawal` (3 streams: `edge_min_b1_empty_cohorts`, `edge_withdrawal_and_overlap`, `edge_b65_channel_boundary`)
  4. `determinism_and_no_observation_leak` (2 checks: byte-identical stdout on replay; byte-identical layouts across all 5 epochs under completely altered queries)
  5. `regime_1_alternating_balanced` (`B=456, L=4`, balanced alternating cohorts `(1,0),(2,0),(1,1),(2,1)`)
  6. `regime_2_L5_skewed_repeated` (`B=444, L=5`, skewed cohorts 48/52, repeated `(1,0)` revision)
  7. `regime_3_overlap_withdrawal_storm` (`B=468, L=4`, heavy S0/S1/S2 accession overlap & withdrawals)
  8. `regime_4_cross_cohort_membership_drift` (`B=480, L=4`, cross-cohort families + shifting memberships)
  9. `regime_5_high_B_heavy_tail` (`B=504, L=4`, heavy clade length skew + nested hierarchy + membership drift)
  10. `regime_6_burst_quarantine_L5_decoy` (`B=456, L=5`, burst Source-2 revisions `(2,0),(2,1),(2,0),(1,0)` + decoy/uncertain query stress)
  11. `aggregate_mean_sla` (6 unweighted 6-regime arithmetic mean ceilings)

---

## 3. Discrimination Control Matrix (Frozen `tests/`)

All private control sources and logs are stored strictly under `authoring/bme-207-bioinformati-megapx-fast-and-space/b-controls/logs/r2/`. All 7 wrong controls scored `0.0`:

| Control | Reward | Pass / Total | Failed Families | Storage (<=4.56) | Writes (<=1.17) | Read (<=20.05) | False Disp (<=0.295) | Quarantine (<=1.555) | Transfer (<=0.540) | Primary Failure Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (untouched starter) | **0.0** | 5 / 61 | 10 / 11 | — | — | — | — | — | — | Incomplete expansion & zeroed screen |
| `ctrl2_b_bypass` (Role B standalone bypass) | **0.0** | 31 / 61 | 8 / 11 | 9.6280 | 2.0000 | 2.4657 | 0.0405 | 33.7895 | 11.2195 | Bypasses `buildSingleIBF` + cost limits |
| `ctrl2_a_bypass` (oracle-cost filter bypass) | **0.0** | 59 / 61 | 1 / 11 | 3.8006 | 0.9305 | 15.1531 | 0.2336 | 1.2588 | 0.4344 | Caught by `direct_member_antibypass` kernel & collision-injection checks |
| `ctrl3_b_decoupled` (Role B static 1-lane/bin) | **0.0** | 33 / 61 | 7 / 11 | 6.7183 | 2.0000 | 2.4657 | 0.0720 | 25.1321 | 8.3387 | Fails storage, writes, quarantine, transfer across all 6 regimes |
| `ctrl4_strong_baseline` (strong competent baseline) | **0.0** | 51 / 61 | 7 / 11 | 3.3730 | 0.8691 | 11.2261 | 0.1861 | **1.6523** | **0.6689** | Fails both `quarantine_peak` and `transfer` means & all 6 regimes (no sub-panel 3-channel striping) |
| `ctrl5_r1_winner` (archived Round 1 winner) | **0.0** | 47 / 61 | 7 / 11 | 3.9695 | 1.0038 | 14.4589 | 0.0825 | **4.2218** | **1.5182** | Fails `quarantine_peak` & `transfer` across all 6 regimes |
| `ctrl6_r0_winner` (archived Round 0 winner) | **0.0** | 47 / 61 | 7 / 11 | 3.0712 | 0.7833 | 3.2575 | 0.1945 | **10.2603** | **3.4543** | Fails `quarantine_peak` & `transfer` across all 6 regimes |
| `oracle` (`solution/solve.sh`) | **1.0** | **61 / 61** | **0 / 11** | **3.8006** | **0.9305** | **15.1531** | **0.2336** | **1.2588** | **0.4344** | Passes 100% of checks |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker` (offline, `cpus=2`, `memory_mb=4096`):

- **Harbor `oracle`**: `reward.txt = 1.0`, `61/61` passed, `0` Harbor exceptions, verifier elapsed **`27.334 s`** (total Harbor job 43 s). Timeout margin: `720.0 / 27.334 = 26.3×` (`>= 4×` required).
- **Harbor `nop`**: `reward.txt = 0.0`, `5/61` passed (`56` failed), `0` Harbor exceptions, verifier elapsed **`8.978 s`** (total Harbor job 22 s).

### Oracle Headroom Table (Harbor `oracle` Run)

Every continuous axis satisfies the `>= 15%` fair oracle headroom requirement on both the 6-regime mean AND the worst individual regime (all values in `15.73%–24.43%`):

| Axis | 6-Regime Mean | Mean Ceiling | Mean Headroom | Worst Regime | Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Active storage (`sum P / E`) | 3.800554 | 4.560 | **+16.65%** | 3.914742 (`regime_4`) | 4.775 | **+18.02%** |
| Build writes (`sum h*m / E`) | 0.930508 | 1.170 | **+20.47%** | 0.999093 (`regime_4`) | 1.218 | **+17.97%** |
| Read traffic (`192*max H / B`) | 15.153063 | 20.050 | **+24.42%** | 15.831579 (`regime_1`) | 20.950 | **+24.43%** |
| False dispatches (`F / (W*B)`) | 0.233574 | 0.295 | **+20.82%** | 0.253360 (`regime_2`) | 0.306 | **+17.20%** |
| Quarantine peak (`3*max G / E`) | 1.258798 | 1.555 | **+19.05%** | 1.373567 (`regime_3`) | 1.630 | **+15.73%** |
| Transfer (`3*max V / E`, e=1..4) | 0.434408 | 0.540 | **+19.55%** | 0.453577 (`regime_3`) | 0.565 | **+19.72%** |

---

## 5. Hygiene & Verdict

- Temporary verification Docker image `bmebench-b-bme-207-bioinformati-megapx-fast-and-space:verify` removed; zero orphaned containers.
- Public files untouched; `tests/NOTICE` preserved.
- Status: **`ready_for_c`**.
