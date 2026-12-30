# Role C Independent Quality, Real-BME-Systems Authenticity & Anonymity Audit — `bme-227-bioinformati-sawfish-improving-lon` (Round 2)

**Verdict:** `ready_for_luna`  
**Score:** `97 / 100`  
**Real Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication Year & Metadata**: `authoring/bme-227-bioinformati-sawfish-improving-lon/seed_spec.json` confirms `pub_year = 2025` (*Bioinformatics*, `btaf136`, DOI `10.1093/bioinformatics/btaf136`).
- **Full-Text Paper Artifacts**:
  - `paper.pdf`: valid PDF 1.4 document, 24 pages, 749,019 bytes (checked via `file -L` and `pdfinfo`).
  - `paper.txt`: 55,211 bytes / 1,452 lines (`>= 14,000` chars requirement satisfied).
- **Provenance Crosswalk**: `PROVENANCE.md` explicitly maps concrete paper sections/operators/equations (partial-order consensus contig graph `+1/-3/-1` in `spoa`, genotyping `+1/-3/-2`, quality allele-mixture likelihood, and depth-bin / Poisson copy-number emissions in `src/depth_bins.rs` and `src/copy_number_segmentation/mod.rs`) to pinned upstream repo files, clearly delineates the MIT-licensed `lib/spoa-rs/spoa-sys/spoa` C++ source boundary, and documents the Round 1 and Round 2 benchmark extensions.
- **Official Upstream Repo & Critical-Path Integration**:
  - `upstream-repo/` resolves cleanly with `git rev-parse HEAD` = `85e8245b7ec2e7533eaefdaf8605a6b0f0c7d5aa`, matching `seed_spec.json` `head_sha`.
  - Byte-for-byte `diff` confirmed that the first 17,606 bytes of `tasks/.../environment/src/graph.cpp` are **identical** to `upstream-repo/lib/spoa-rs/spoa-sys/spoa/src/graph.cpp`, followed immediately by the `// BEGIN EXTENSION` marker.
  - `main.cpp` directly runs `spoa::AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2)`, `aligner->Align(...)`, `graph.AddAlignment(...)`, `graph.Evidence(...)`, and `Graph::Resolve(...)` on every locus.
  - Role B enforces byte-exact SHA-256 integrity on all 8 immutable files + `src/graph.cpp` prefix and proved `standalone_bypass = 0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- Case-insensitive scan across the entire `tasks/bme-227-bioinformati-sawfish-improving-lon/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **zero matches** for:
  - Paper title, authors (`saunders`, `holt`, `eberle`, `kronenberg`, `sawfish`), venue, DOIs (`10.1093`, `10.1101`, `btaf136`, `608674`), bioRxiv/arXiv/GitHub/GitLab URLs, or `pacificbiosciences`/`pacbio`.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- Secondary scan for `http://`, `https://`, `@`, and `copyright` found only Robert Vaser's standard MIT license/copyright headers on the vendored `spoa` C++ library files (zero URLs or emails).
- `task.toml` has `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)
- **Authentic Computation**: Genuine compiled C++17 bioinformatics structural-variant genotyping and phasing problem operating directly on populated `spoa::Graph` partial-order alignment DAGs (`Graph::Evidence`) coupled with joint Bayesian diploid pedigree inheritance, multi-site breakpoint-spanning/chimeric molecule capture, shared phase-switch scaffold `Z(s,i)`, 3-visit serial Poisson haplotype-binned copy depth, and terminal mosaic copy-neutral LOH (`cnLOH`) inference (`Graph::Resolve`).
- **Container & Execution Constraints**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, and copies only workspace sources.
  - Strictly offline, CPU-only (`<= 2` threads), bounded by `RLIMIT_AS = 1400 MiB` (`<= 3 GiB` RAM+VRAM) and `RLIMIT_FSIZE = 192 MiB`, and verified byte-for-byte deterministic across isolated replays.
- **Oracle Cleanliness**: `solution/solve.sh` only appends `model.inc` and `resolve.inc` below `// BEGIN EXTENSION` in `src/graph.cpp`. Scan of `solution/` confirmed zero references to `/tests/`, `/logs/`, or any of the 17 forbidden I/O/process/network identifiers.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)
- **Anti-Shortcut**: Non-trivial coupled statistical/graph inference across 20,000 shuffled blocks in 4 hidden acquisition regimes; cannot be solved by self-fuzzing or closed-form KKT checks. `CONTRACT.md` specifies the generative model, invariants, and scoring metrics cleanly without leaking dynamic-programming or inference recipes.
- **100% Fairness & Headroom**:
  - Every invariant, tolerance (`1e-6` / `1e-7`), metric definition, and all 30 SLA ceilings are explicitly stated in `environment/CONTRACT.md`.
  - Minimum oracle headroom across all 30 continuous SLA axes is **`18.32%`** (`group1_GBrier`: `0.140023 <= 0.171431`), exceeding the `>= 15%` fair headroom floor.
  - Zero flaky host-load microbenchmarks: 20,000-block scored execution takes `24.90 s` against a `300 s` limit (`12.0×` margin); total Harbor verifier time is `38.47 s` against `600 s` (`15.6×` margin).
- **Control Discrimination (`B-REPORT.md`)**:
  - `nop`: `0.0` (15/54)
  - `standalone_bypass`: `0.0` (2/42)
  - `decoupled_static`: `0.0` (24/54, fails 5/8 families)
  - `strong_competent_baseline`: `0.0` (25/54, fails 5/8 families)
  - `r1_winner_germline_exact` (previous Round 1 winning strategy): `0.0` (30/54, fails 5/8 families)
  - `strong_r1_plus_stage2_mosaic` (exact R1 joint germline+phasing HMM + decoupled Stage-2 3-visit mosaic cnLOH HMM): `0.0` (30/54, fails all 6 pooled axes and all 4 hidden groups)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)
Directly verified Role B's Harbor 0.28.0 artifacts on disk (no redundant re-run needed; Harbor timestamps `2026-12-30 21:43` strictly post-date latest task file edit `2026-12-30 21:38`, and both trials share identical `task_checksum = 982d4d9e020691fc35eb8f8c2b7b1b4fe098b06086634f3ee1ba52818428077b`):
- **`bme-227-bioinformati-sawfish-improving-lon-oracle`** (`bme-227-bioinformati-sawfish-imp__fReCAV7`):
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`, verifier duration `38.47 s`.
  - `verifier/results.json`: `54 / 54` checks passed across all 8 hidden families (`source_integrity_and_build`, `isolated_method_probes`, `boundary_and_determinism`, `pooled_sla_and_invariants_budget`, and `hidden_group_1`..`4`).
- **`bme-227-bioinformati-sawfish-improving-lon-nop`** (`bme-227-bioinformati-sawfish-imp__oyLGxCy`):
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`, verifier duration `16.20 s`.
  - `verifier/results.json`: `15 / 54` passed, `39` failed across 6/8 families.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`) (PASS)
1. **Serial Copy-Depth Emission Law (`tests/hidden_bench.cpp` L176–192 vs `CONTRACT.md` L45–62)**: Confirmed exact match for `C(s,h,i) = 1 + change[i]*X(s,h,i)`, child-2 clone multiplicity `1 ± rho[T,v]` for `i >= K`, phase orientation mapping `h = b XOR Z(s,i)`, Poisson rate `0.15 + exposure * ((1-leakage)*D(h) + leakage*D(1-h))`, and visit ordering (visit 2 for samples `0..3`, then child 2 visits `0` and `1`).
2. **Mosaic Tract/Shift Scoring, Invariants & 30 SLA Ceilings (`tests/hidden_bench.cpp` L24–30, L490–589 vs `CONTRACT.md` L92–117)**: Confirmed exact match for `P[j] in [0,1]`, `sum(P) <= 1+1e-6`, `|Q[j]| <= P[j]+1e-6`, `sum(|Q|) <= G_het+1e-6`, monotone `P[j]` (`-1e-6`), 5-class `Tract` Brier score, 3-visit `Shift` MSE with `0.5 * sum_j rho[floor(j/2),v] * Q[j]`, and all 30 numeric SLA ceilings in `kLimits[5][6]`.
3. **Isolated Method Probes (`tests/probe_driver.cpp` L74–195 vs `CONTRACT.md` L119–123)**: Confirmed exact alignment of direct `Graph::Resolve` pre-`Evidence` checks (`mean_g0 > 0.70`, `mean_g2 > 0.70`), empty noise, 8bp 1-sub exact reads + `alias=0.98` inversion (`> 0.70`), and `AAAACCCCGGGG`/`TTTTCCCCGGGG` anchor `+5` (`> 0.80`), shared `-8` (`|w0-0.5| < 0.05`), and deleted-A `gap=0.30` (`> 0.80`).

---

## 7. Final Decision
Approved as **`ready_for_luna`** (`score = 97`, `defects = []`).
