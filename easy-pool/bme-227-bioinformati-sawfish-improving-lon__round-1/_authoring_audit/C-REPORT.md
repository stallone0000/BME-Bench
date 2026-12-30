# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-227-bioinformati-sawfish-improving-lon` (Round 1)

**Verdict**: **APPROVED (`ready_for_luna`)**
**Audit Score**: **96 / 100**
**Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)
- **Publication Metadata (`seed_spec.json`)**:
  - Title: *Sawfish: improving long-read structural variant discovery and genotyping with local haplotype modeling*
  - Venue / Year: *Bioinformatics*, **2025** (`pub_year = 2025`, DOI `10.1093/bioinformatics/btaf136`).
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-227-bioinformati-sawfish-improving-lon/paper.pdf`: Verified valid PDF (`PDF document, version 1.4, 24 page(s)`).
  - `authoring/bme-227-bioinformati-sawfish-improving-lon/paper.txt`: Verified **55,211 bytes** (`>= 14,000` chars required), containing full text of Saunders et al.
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified on disk with `git rev-parse HEAD` = `85e8245b7ec2e7533eaefdaf8605a6b0f0c7d5aa` (exact match to `seed_spec.json`).
- **Provenance Crosswalk (`PROVENANCE.md`)**:
  - Maps concrete paper sections, algorithms, and equations (breakpoint clustering, POA consensus contig assembly with `spoa` `+1, -3, -1`, local allele genotyping `+1, -3, -2`, posterior genotyping model `P(G|D)`, and Round 1 interval copy-number depth/Poisson emission grounding in `src/depth_bins.rs::get_depth_bins` and `src/copy_number_segmentation/mod.rs::{get_expected_depth,get_depth_emission_lnprob}`) directly to upstream files.
- **Substantive Critical-Path Source Integration**:
  - The upstream MIT-licensed C++17 `spoa` partial-order alignment sequence graph engine (`lib/spoa-rs/spoa-sys/spoa/src/{graph.cpp,alignment_engine.cpp,sisd_alignment_engine.cpp,sisd_alignment_engine.hpp}` and `include/spoa/{graph,alignment_engine}.hpp`, MIT license retained) is compiled from source in `environment/`.
  - `environment/src/graph.cpp` matches upstream `graph.cpp` byte-for-byte through the 17,626-byte prefix ending at `// BEGIN EXTENSION\n` (verified SHA-256 `2a19d606dc7feda6cfb6e3e70c7998113b76431adf6551e68b8863e4553a7a24`), and all 8 frozen files match `tests/manifest.sha256`.
  - `main.cpp` invokes `spoa::AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2)` and `Graph::AddAlignment` on every template and molecule tile at every site before calling `Graph::Evidence` and `Graph::Resolve`.
  - Role B confirmed `standalone_bypass` scores **`0.0`** (9/32 checks; blocked by clean isolated rebuild and compiled `probe.cpp` stage-isolation tests).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Full case-insensitive regex sweep for paper title, author names (`sawfish`, `pacificbiosciences`, `pacbio`, `saunders`, `holt`, `eberle`, `kronenberg`, `belyeu`, `rowell`), venue/DOI/preprint identifiers (`biorxiv`, `btaf136`, `10.1093`, `10.1101`, `arxiv`), and repository URLs (`github.com`, `gitlab.com`): **0 matches (`CLEAN_AGENT_VISIBLE`)**.
  - No task-root `README.md` exists; `environment/LICENSE` contains only the MIT notice for Robert Vaser's `spoa` library.
- **Entire Task Directory (`tasks/bme-227-bioinformati-sawfish-improving-lon/**`)**:
  - Full sweep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), shared storage paths (`/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches (`CLEAN_ALL_INFRA`)**.
  - Zero symlinks inside `tasks/bme-227-bioinformati-sawfish-improving-lon/`.
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `gpus = 0`, no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic Bioinformatics Workload**:
  - Extends a real C++17 partial-order sequence graph alignment engine (`spoa::Graph`) to perform coupled long-read breakpoint junction sequence error inference (`alias`, `anchor`, single-base `gap` indel, `substitution`) and interval haplotype-binned Poisson copy-number depth modeling (`change in {-1, +1}`, `exposure`, `leakage`), jointly with shared Markov phase-scaffold switching (`Z(s,i)`, `flip(s,i)`), allele-specific molecule capture bias (`retention`), chimeric `split` molecules with last-site phase `tag`/`tag_error`, and 4-member nuclear family Mendelian transmission `(A, B, C, D, u, v)`.
  - Not a synthetic stdin/stdout JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps the default root user, sets `WORKDIR /workspace`, and runs 100% offline and deterministically (CPU-only, `gpus = 0`, no `docker-compose.yaml` needed).
  - Enforced runtime limits (`RLIMIT_AS = 1400 MiB`, `RLIMIT_FSIZE = 96 MiB`, 2 CPU threads) stay strictly within `<= 3 GiB` RAM+VRAM.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)
- **No Closed-Form Recipe Leak / Not Self-Fuzzable**:
  - `CONTRACT.md` specifies the complete probabilistic generative model, exact `Graph::Evidence` -> `Graph::Resolve` stage boundary, hard output invariants, and exact binary64 scoring formulas without prescribing an inference algorithm or leaking closed-form DP/sampling equations.
  - Because evaluation scores 4 coupled metrics (`GErr`, `GBrier`, `Path`, `Cis`) across 16,000 shuffled blocks spanning 4 disjoint hidden acquisition regimes (`capture_dropout`, `chimera_phase_switch`, `noisy_clipped_junctions`, `asymmetric_pedigree`), trivial shortcuts or local heuristics cannot satisfy all 20 continuous ceilings.
- **100% Fairness & Headroom Verification**:
  - Every tested requirement, parameter range, invariant, metric formula, and SLA limit in `tests/verifier.cpp` and `tests/probe.cpp` matches `instruction.md` + `environment/CONTRACT.md`.
  - Oracle headroom across all 20 continuous metrics is **`+16.39%` to `+24.70%`** (strictly `>= 15%`; Pooled headrooms `+19.09%` to `+19.59%`).
  - Role B's independent blind exact Bayes solver (`ref_bayes`), implemented solely from `CONTRACT.md`, independently passes `32/32` with nearly identical scores (`Pooled GErr 0.08544` vs oracle `0.08539`; `Pooled Cis 0.03121` vs oracle `0.03172`).
  - Zero host-load microbenchmarks; verifier executes in `27.95 s` vs `600 s` timeout (`21.5x` margin).
- **Non-Trivial Control & Round 0 Strategy Rejection (`authoring/.../b-controls/r1/results/*.json`)**:
  - Verified all 8 non-oracle control JSON receipts on disk:
    - `nop`: `0.0` (9/32)
    - `standalone_bypass`: `0.0` (9/32)
    - `decoupled_static`: `0.0` (12/32, fails all 4 regimes)
    - `strong_2step` (competent classical 2-step solver): `0.0` (12/32, Pooled `GErr=0.13847`, `Cis=0.16121`, fails all 4 regimes)
    - `r0_winning_strategy` (archived Round 0 winning strategy): `0.0` (12/32, Pooled `GErr=0.26588`, `Cis=0.15391`, fails all 4 regimes; also independently confirmed by Role A's recovery check against trial `8iDMRwp`)
    - `strong_no_z_phase`: `0.0` (20/32)
    - `strong_no_retention`: `0.0` (16/32)
    - `strong_no_split`: `0.0` (30/32, fails `g2_cis` and `g4_cis`)
- **Solution Integrity (`solution/solve.sh`, `model.inc`, `resolve.inc`)**:
  - Appends clean C++17 code below `// BEGIN EXTENSION` in `/workspace/src/graph.cpp`, reads no `/tests/` paths, uses fixed seed `mt19937 rng(92813)` for deterministic byte-identical replay.

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Redundant Re-Run)
Inspected native Harbor 0.28.0 trial outputs under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle Trial (`bme-227-bioinformati-sawfish-improving-lon-oracle/bme-227-bioinformati-sawfish-imp__2JAxd7M`)**:
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, elapsed `46 s` (`2026-12-30T12:36:37Z` to `12:37:23Z`).
  - `verifier/results.json`: `32/32` checks passed across all 8 families (`integrity_and_build` 4/4, `stage_isolation_and_graph_probe` 4/4, `boundary_and_determinism` 3/3, `pooled_sla_and_execution` 5/5, `regime_g1..g4` 4/4 each); `scored_run_sec = 19.666 s`, `output_bytes = 26,316,621`, `line_count = 16,000`, `bad_lines = 0`.
- **Nop Trial (`bme-227-bioinformati-sawfish-improving-lon-nop/bme-227-bioinformati-sawfish-imp__VqV6Skk`)**:
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`.
  - `verifier/results.json`: `9/32` checks passed, `23/32` failed (`resolve_direct_isolation`, `evidence_snp_alias`, `evidence_anchor_indel`, and all 20 pooled/group accuracy checks).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)
1. **Stage Isolation & Anchor/Indel Graph Probe (`tests/probe.cpp`)**:
   - Test 1 calls `Graph::Resolve` directly before any `Graph::Evidence` invocation with 4 reads/sample at `0.99/0.01` vs `0.01/0.99` and checks `mean_g0 > 0.70` and `mean_g2 > 0.70` (oracle achieves `0.9385` / `0.9351`). Faithfully enforces the `CONTRACT.md` stage-isolation contract.
   - Test 4 verifies positive (`+5`) and negative (`-8`) anchor slicing (`[0,5)` vs `[len-8,len)`) and 1-bp deletion handling (`AAAC` from `AAAAC`), including symmetric `0.5` expectation when the `-8` suffix `CCCCGGGG` is identical across both branches. Matches `CONTRACT.md` verbatim.
2. **Generative Law & 24 Boundary Cases (`tests/verifier.cpp`)**:
   - Verified copy count `C(s,h,i) = 1 + change[i] * X(s,h,i)`, bin-to-chromosome mapping `h = b ^ Z[i][s]`, Poisson mean `0.15 + ex * ((1 - leak)*Ch + leak*Cother)`, capture weights `W(h,S)`, chimeric `split` singleton draws, endpoint `tag = last_h ^ Z[last_site][s] ^ err_bit` (including on split molecules), and `simulate_read` error order (`alias` -> `anchor` -> `gap` -> `substitution`). Exact match to `CONTRACT.md`.
   - Verified all 24 adversarial boundary specs obey every `CONTRACT.md` range (`n in [3,16]`, `m in [1,240]`, `L in [4,128]`, `f in (0,1)`, `retention in [0.03,2.0]`, `leakage/flip/tag_error in [0,0.5]`, `exposure in [0,8]`, valid anchors `>= 2` and `<= min_len`).
3. **Scoring Formulas & Threshold Table (`tests/verifier.cpp`)**:
   - Verified `LIMITS[5][4]` matches all 20 cells of the `CONTRACT.md` table identically.
   - Verified `GErr`, `GBrier` (sum over `d=0,1,2`), `Path` (global swap `min(h_dir, h_swp) / (2*n)`), and `Cis` (evaluated strictly on truth double-heterozygotes `gi==1 && gj==1` with target `1{tx[i]==tx[j]}`) match `CONTRACT.md` verbatim.
