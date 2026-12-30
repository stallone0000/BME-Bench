# Role C Independent Engineering, Real-Systems & Anonymity Audit — Round 1 (`bme-153-genomeresear-scistree2-enables-lar`)

**Verdict**: `ready_for_luna`  
**Audit Score**: **98 / 100**  
**Defects Found**: **0**  
**Theme / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`)

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification (PASS)

| Check | Requirement | Observed Result | Status |
|---|---|---|---|
| Publication Year | `pub_year in (2025, 2026)` | `2025` (*Genome Research*, DOI `10.1101/gr.280542.125`) | **PASS** |
| Full-Text Paper (`paper.txt`) | Exists on disk, `>= 14,000` chars | Exists (`15,240` bytes via valid symlink) | **PASS** |
| PDF Paper (`paper.pdf`) | Exists on disk, valid PDF | Valid PDF v1.5, 7 pages (`file -L` & `pdfinfo` verified) | **PASS** |
| Upstream Repo (`upstream-repo/`) | Exists with exact `head_sha` | Exact match: `a11dd47149e14ae585a20d0f19aad323605efa26` | **PASS** |
| Provenance Mapping (`PROVENANCE.md`) | Concrete Paper/Method ↔ Upstream Repo ↔ Task files | Complete 8-row mapping covering §3.3 IS objective, $O(mn^2)$ 1-rSPR/B&B/ancestral SPR/reroot (`ScistLocalSearch` → `CltLocalSearch`), NJ/NNI, tree/matrix C++ data structures, and Python read-count/tree modules | **PASS** |
| Critical-Path Integration | Upstream source genuinely executed on hot path (`standalone-bypass == 0.0`) | `/workspace/src/` compiles upstream C++11 core to `/workspace/src/clt_engine`; Role B's `I1_antibypass_critical_path` verifies both full-size `HAPLOID` invocation (`>= floor(0.5m) × floor(0.8n)`) AND causal influence via reversed-caterpillar perturbation; `r1_control2_dummy_bypass` fails `0.0` (`native: False`) | **PASS** |

---

## 2. Day-1 Anonymity, Hygiene & Container Compliance (PASS)

- **Zero Provenance / Identity Leaks**: Recursive case-insensitive grep across all files in `tasks/bme-153-genomeresear-scistree2-enables-lar/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **0** occurrences of:
  - Paper title, upstream tool name (`scistree`/`scist`), authors (`yufeng`, `haotian`, `yiming`, `teng gao`), venue (`genome research`), DOI (`10.1101`, `280542`), arXiv/bioRxiv/GitHub/GitLab URLs, or personal paths (`haz19024`, `uconn`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups/paths (`labdata`, `/data/shared`), or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Binary Fixture Inspection**: Inspected all 4 `.npy` members inside `environment/smoke/smoke_reads.npz` (`ref_counts.npy`, `alt_counts.npy`, `cell_names.npy`, `site_names.npy`) — clean, zero leaks.
- **`task.toml` & Workspace Hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `allow_internet = false`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 1200.0`, `agent.timeout_sec = 3600.0`, no `[verifier.environment]`.
  - Zero stale `__pycache__`, `.pyc`, `.o`, or pre-built `clt_engine` artifacts in `tasks/`. No `tests/Dockerfile`.

---

## 3. Real-BME-Systems Authenticity & Resource Envelope (PASS)

- **Authentic Systems Biology Workload**: Integrates three genuinely coupled biomedical engineering subsystems grounded in the upstream repository:
  1. **Native C++11 Phylogenetic Search Engine (`/workspace/src/clt_engine`)**: Missing-data-aware Neighbor-Joining, fast $O(mn^2)$ rooted-SPR + ancestral regrafts + subtree re-rooting, and exact infinite-sites log-likelihood certificates scaling up to `400 × 820`.
  2. **Single-Cell DNA-seq Clonal Atlas Pipeline (`python3 -m clt_infer.cli`)**: Coupled inference handling heterogeneous per-cell ADO (`[0.03, 0.85]`), MDA WGA Beta-Binomial overdispersion, subclonal CNV allelic skew, site-specific FP hotspots, pure wild-type paralog artifacts, rare-subclone protection, and depth-matched 4-chromosome droplet doublets.
  3. **Causal Serial Plasma ctDNA Monitoring (`python3 -u -m clt_infer.monitor`)**: Irreversible 32-site panel design, adaptive 8-probe selection per draw under 8% probe dropout, and online singlet-simplex lineage deconvolution across two-compartment renewal/lag physical dynamics (`18 atlases × 4 regimes × 12 series × 12 draws = 10,368` scored draws).
- **Dockerfile & Offline/Memory Discipline**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user, compiles `/workspace/src/clt_engine` offline during image build, and runs 100% deterministically offline. Observed Harbor oracle peak child RSS is `0.413 GiB` (`<= 3.0 GiB` limit).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **Non-Triviality & Zero Recipe Leaks**: Neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem. `environment/CONTRACT.md` specifies schemas, generative physics, exact §3.3 objective, metrics, and SLA limits completely without leaking solution algorithms (no DP table layouts, EM formulas, LRT cutoffs, or particle-filter resampling recipes).
- **`solution/solve.sh` Integrity**: Verified zero references to `/tests/`, verifier modules, or `reward.txt`. Implements authentic C++11 rSPR/B&B/reroot (`CltLocalSearch`, `CltGenotype`, `CltPerfPhyImp`), coupled Beta-Binomial/ADO/LRT/doublet EM (`probability.py`, `cli.py`), and stratified posterior-resampling serial monitor (`monitor.py`).
- **Discrimination Controls Verified on Disk (`authoring/.../b-controls/r1-ctrl*-logs/`)**:
  - `nop` (Harbor native): **`0.0`** (`10/39` cases)
  - `r1_control2_dummy_bypass` (dummy side-effect `clt_engine` call + Python UPGMA): **`0.0`** (`4/39` cases, `native: False` caught by causal-influence perturbation)
  - `r1_control3_decoupled_static` (log-space Binomial + starter engine + static round-robin monitor): **`0.0`** (`12/39` cases)
  - `r1_control4b_global_strong_monitor` (fast C++ rSPR + global scalar Binomial + strong classical monitor): **`0.0`** (`23/39` cases)
  - `r1_control4c_strong_monitor_oracle_atlas` (full oracle atlas + strong classical/myopic monitor): **`0.0`** (`34/39` cases; fails all 4 serial regimes + pooled: `influx=0.2058 > 0.180`, `burden=0.1168 > 0.101`)
  - `r1_control4d_diverse_myopic_monitor` (full oracle atlas + orthogonalized Fisher-shrinkage myopic monitor): **`0.0`** (`34/39` cases; fails all 10 serial RMSE thresholds across all 4 regimes + pooled)
  - `r1_control5_r0_winner_strategy` (archived Round 0 winning strategy upper bound): **`0.0`** (`34/39` cases; fails all 4 serial regimes + pooled: `influx=0.2881 > 0.180`, `burden=0.1984 > 0.101`)

---

## 5. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) (PASS)

1. **Exact §3.3 Infinite-Sites Objective & Certificate (`run_verifier.py` vs `CONTRACT.md §3.2–3.3, §6.1`)**:
   - `evaluate_exact_objective` re-reads exact written `HAPLOID` probabilities, clamps to `[1e-5, 1-1e-5]`, sums $g_{s,c} = \log(1-p_{s,c}) - \log p_{s,c}$ over all leaf and internal clades (including root), and checks both printed log-likelihood and `.genos.imp` log-likelihood within `max(0.01, 1e-5 * |exact_ll|)` plus exact clade consistency. Matches `CONTRACT.md` verbatim.
2. **Single-Cell Observation Model & Atlas Metrics (`workload_gen.py`, `run_verifier.py` vs `CONTRACT.md §4.2, §6.2`)**:
   - Verified `simulate_reads_regime` matches the exact heterozygous ADO (`δ/2` WT, `δ/2` hom-alt, `1-δ` Beta-Binomial with `μ=0.5` or skewed CNV `μ`) and diploid 4-chromosome doublet dropout (`p_chr = min(0.45, δ/2)` conditioned on `>= 1` surviving chromosome) equations in `CONTRACT.md §4.2`.
   - Verified `BATCH` (`tree`, `order`, `calls`, `mixtures`) and `ENGINE` (`engine_tree`, `advantage`) formulas and every pooled/extreme threshold match `CONTRACT.md §6.2` to the exact digit.
3. **Serial Plasma Recurrences, Protocol & RMSE Aggregation (`surveillance.py`, `run_verifier.py` vs `CONTRACT.md §5, §6.3`)**:
   - Verified `x[t] = (1-r)x[t-1] + r f[t]`, `z[t] = l z[t-1] + (1-l)x[t]`, `D ~ Poisson(d)` with 8% zeroing, `alt ~ Binom(D, e + (1-2e) p z[t,s]/2)`, `b[t] = H w[t]`, `y[t] = (1-r)y[t-1] + r b[t]`, `|sum(w)-1| <= 1e-7`, 65,536-byte line cap, strict JSON constant rejection, immutable atlas/input byte-equality check, and regime/pooled RMSE aggregation (`sqrt(mean of 4 regime MSEs)`). All 4 regime bounds in `MODES` lie strictly inside `CONTRACT.md §5.1` intervals, and all 10 `SERIAL` limits match `CONTRACT.md §6.3` exactly.
4. **Boundary Numerical Stability (`run_verifier.py`, `workload_gen.py` vs `CONTRACT.md §6.1`)**:
   - Verified `B01` 8-cell, 2-clade `1200/1200` vs `2000/10` marker (`>= 3` balanced, `0` remaining), all-zero site (`sum == 0`), and `1500` pure-allele entries match `CONTRACT.md §6.1` exactly.

---

## 6. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run Required)

Receipts inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-153-genomeresear-scistree2-enables-lar-{oracle,nop}` (both post-date all `tasks/` modifications at `2026-12-30 12:25:18 +0800`):

- **Oracle (`bme-153-genomeresear-scistree2-e__rVusnaU`, finished `12:31:54 +0800`)**:
  - `verifier/reward.txt == 1.0`, `result.json: exception_info == null`, `verifier/results.json`: `39/39` passed across all 9 families (`F1`–`F9`), all 7 invariants `True`, `total_verify_sec = 261.075s` (`4.60×` headroom vs `1200s`).
  - **Oracle Continuous Headroom**: Every single one of the 22 continuous metrics exceeds the `>= 15%` fairness requirement (`15.83%` minimum on `mixtures pooled` `0.02315 <= 0.0275`; `16.70%–27.32%` across all other 21 metrics).
- **Nop (`bme-153-genomeresear-scistree2-e__ALHjhKg`, finished `12:29:27 +0800`)**:
  - `verifier/reward.txt == 0.0`, `result.json: exception_info == null`, `verifier/results.json`: `10/39` passed, fails `boundary` invariant and all 6 quantitative axes + all 4 serial regimes (`total_verify_sec = 166.752s`).

---

## Final Decision

All hard-reject gates (2025 paper + exact repo SHA grounding, critical-path native integration, zero anonymity/hygiene leaks, real-BME-systems authenticity, fairness & exact contract-verifier alignment, `>= 15.8%` oracle headroom across all 22 metrics, 7 failing wrong controls including strong classical/myopic monitors and the Round 0 winner, and clean native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts) pass with **0 defects**. Approved as **`ready_for_luna`**.
