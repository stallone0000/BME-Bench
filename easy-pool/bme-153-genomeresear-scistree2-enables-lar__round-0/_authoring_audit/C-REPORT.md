# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-153-genomeresear-scistree2-enables-lar`)

**Audit Verdict**: **`ready_for_luna`** (`score: 95 / 100`, **0 real defects**)  
**Audit Scope**: Post-Role-B repair re-audit verifying the `CLI_engine_flags_and_formats` (`-i <init_tree_file>`) verifier fix alongside full Paper/Repo provenance, Day-1 anonymity, Real-BME-Systems authenticity, fairness/anti-shortcut soundness, and native Harbor 0.28.0 receipts.

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Verification (PASS)

- **Seed Specification (`authoring/bme-153-genomeresear-scistree2-enables-lar/seed_spec.json`)**:
  - `pub_year`: `2025` (valid `in (2025, 2026)`).
  - Venue: *Genome Research* (`DOI: 10.1101/gr.280542.125`), Repo: `https://github.com/yufengwudcs/scistree2`.
- **Full-Text Paper Assets on Disk**:
  - `authoring/bme-153-genomeresear-scistree2-enables-lar/paper.txt`: **15,240 bytes** (`>= 14,000` chars).
  - `authoring/bme-153-genomeresear-scistree2-enables-lar/paper.pdf`: Valid 7-page PDF (`90,997` bytes, `pdfinfo` verified; plus `upstream-repo/src/ScisTree2-UserManual.pdf` present).
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Explicitly maps the paper's rooted infinite-sites ML objective, $O(mn^2)$ 1-rSPR DP tables (`tblQ`, `tblM0`, `tblM0a`, `tblM1`, `tblM2`), branch-and-bound regraft pruning, ancestral SPR, multi-SPR, fast subtree re-rooting, NNI baseline, zero-rooted NJ, read-count genotype probability model, and tree/metric utilities to exact upstream repo files and anonymized task workspace files.
- **Official Upstream Repository (`upstream-repo/`)**:
  - Present on disk with exact `git rev-parse HEAD` == `a11dd47149e14ae585a20d0f19aad323605efa26` matching `seed_spec.json`.
  - Substantive source-code integration on the critical execution path: 40+ C++11 files (`environment/src/`) and Python package modules (`environment/clt_infer/`) are directly adapted and anonymized from `upstream-repo/`. Live exec-shim verification (`I1_antibypass_critical_path`) confirms `/workspace/src/clt_engine` runs on the critical path (`standalone-bypass` control scores `0.0` with `I1_build_and_antibypass: False`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Recursive Case-Insensitive Leak Scan across `tasks/bme-153-genomeresear-scistree2-enables-lar/`**:
  - Scanned all 64 files (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title, author names (`Haotian`, `Yiming`, `Teng Gao`, `Yufeng`), venue (`Genome Research`), DOI (`10.1101`, `280542`), arXiv/bioRxiv IDs, GitHub/GitLab URLs, upstream tool name (`scistree`), upstream personal path (`haz19024`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Result: **`CLEAN_ZERO_LEAKS`**.
- **Metadata & Hygiene**:
  - `task.toml`: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`.
  - Zero task-root `README.md`, zero `__pycache__` or `.pyc` files in `tasks/`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Container & Build (`environment/Dockerfile`)**:
  - Authorized base image: `FROM bmebench-base-compbio-gpu:arm64` (CPU-only execution; `needs_gpu: false`).
  - Keeps default root user, compiles native ARM64 ELF `/workspace/src/clt_engine` via `make -C /workspace/src`, runs 100% offline deterministically.
  - Memory footprint: peak child RSS `0.414 GiB <= 3.0 GiB` budget.
- **Domain Authenticity**:
  - Genuine C++11 + Python computational biology / single-cell genomics system combining fast exact-objective rooted-SPR/ancestral-SPR/rerooting phylogenetic search with probabilistic scDNA-seq modeling (heterogeneous per-cell ADO, WGA Beta-Binomial overdispersion, subclonal CNV allelic skew, site-specific FP hotspots & paralog artifact LRT, rare-subclone protection, and depth-matched 4-chromosome diploid doublet decomposition).
  - Neither an offline stdin/stdout JSONL puzzle nor a generic black-box ML wrapper.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **Non-Triviality & Contract Integrity**:
  - Combinatorial NP-hard phylogenetic local search coupled with stochastic hierarchical scDNA-seq inference; not self-fuzzable or self-certifiable.
  - `environment/CONTRACT.md` specifies all I/O schemas, exact Section 3.3 objective, hard invariants I1–I5, metric formulas, and dual-lock passing thresholds without leaking closed-form recipes.
  - `solution/solve.sh` contains zero references to `/tests/`, `/logs/`, verifier files, or network calls.
- **Ground-Truth Spot-Check (3 Tricky Verifier Assertions vs `CONTRACT.md`)**:
  1. **Repaired `CLI_engine_flags_and_formats` (`tests/run_verifier.py` L359–477)**: Verified Role B's repair cleanly fixes the Round 0 bug flagged in `C-FINAL-REPORT.md`. Step 2 accepts either implicit `1..n` or explicit cell names (`c1..c20`) from `-v -n`, and uses `format_newick(nj_root, name_to_1based) + ";"` to guarantee `init.nwk` passed to `-i <init_tree_file>` **always** contains valid 1-based integer indices `1..n` per `CONTRACT.md §3.1`. `parse_engine_stdout()` also splits on exact field markers and `run_antibypass_check()` prioritizes the `HAPLOID`-headered input file.
  2. **Exact Objective Certificate `I4` (`tests/run_verifier.py` L113–149, L270–308)**: Re-reads exact rounded floats from the written `HAPLOID` file, clamps to `[1e-5, 1 - 1e-5]`, evaluates $\ell(T)$ via exact bottom-up DP matching `CONTRACT.md §3.3`, verifies printed LL and `.genos.imp` LL within `max(1e-2, 1e-5 * |exact_ll|)`, and confirms zero infinite-sites clade conflicts.
  3. **Quantitative Metrics & Numerical Stability `B01` (`tests/run_verifier.py` L224–250, L480–566, L868–900)**: Proper clade F1 (`tree_err`), vectorized strict ancestor-descendant site-pair F1 (`mut_err`), mutant-state F1 (`geno_err`, `dbl_geno_err`), artifact FP rate (`art_fp`), doublet F1 (`dbl_err`), `false_dbl_rate`, and extreme-depth `1200/1200` + all-zero boundary stability all align 100% with `CONTRACT.md §6`.
- **Oracle Headroom & Discrimination Controls**:
  - Every continuous metric maintains `>= 16.6%` fair oracle headroom (`16.6%` on `max_tree_err`, `20.1%` on `mean_engine_tree_err`, `26.9%–100.0%` on remaining axes; `2.63×` runtime headroom on Axis 5 under host load and `5.55×` uncontended; `3.77×–9.18×` verifier timeout headroom).
  - Verified all 5 wrong controls in `authoring/.../b-controls/` fail (`reward = 0.0`): `nop` (`11/26`), `standalone-bypass` (`5/26`, fails `I1`), `decoupled-static-naive` (`12/26`), `strong-competent-classical` (`9/26`, fails 5/5 axes), and `strong-competent-global-fast-rspr` (`18/26`, fails Axis 1 & Axis 4 across 5 hidden families).

---

## 5. Verified Native Harbor 0.28.0 Receipts (Post-Repair)

Inspected Role B's post-repair native Harbor 0.28.0 artifacts (both executed after `tests/run_verifier.py` was updated at `2026-12-30 09:28:57 +0800`; `tests/__pycache__` was cleaned before the final `oracle` run):

- **Oracle (`bme-153-genomeresear-scistree2-enables-lar-oracle/bme-153-genomeresear-scistree2-e__EurYsFd`)**:
  - Timestamp: `2026-12-30T01:42:51Z` -> `2026-12-30T01:46:38Z`
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `rewards: {"reward": 1.0}`, `task_checksum: 7ca9935fb241e9180a4a55d82c309bc6e221e629032c0ac93aaa9d7fe7044d52`
  - `verifier/results.json`: **`26/26` cases pass**, all 7 invariants `True`, all 5 axes `passed: True` (`mean_tree_err=0.14097`, `max_tree_err=0.32530`, `mean_mut_err=0.04020`, `mean_geno_err=0.01767`, `max_art_fp=0.0`, `mean_dbl_err=0.0`, `mean_dbl_geno_err=0.02307`, `max_false_dbl_rate=0.0`, `mean_delta_ll=+0.184878`, `min_delta_ll=+0.129676`, `mean_engine_tree_err=0.33954`, `axis5_runtime=22.808s`, `total_verify_sec=158.966s`, `peak_child_rss_gib=0.414 GiB`).
- **Nop (`bme-153-genomeresear-scistree2-enables-lar-nop/bme-153-genomeresear-scistree2-e__RWYyxth`)**:
  - Timestamp: `2026-12-30T01:35:01Z` -> `2026-12-30T01:36:33Z`
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `rewards: {"reward": 0.0}`
  - `verifier/results.json`: **`11/26` cases pass**, `0/5` axes pass, `boundary_stability: False`, `total_verify_sec=77.262s`.

---

## 6. Score Breakdown (`95 / 100`)

| Audit Dimension | Score | Notes |
|---|---:|---|
| 2025–2026 Paper + Official Repo Grounding | 25 / 25 | Full-text manual + Genome Research 2025 + pinned `scistree2` SHA + deep C++/Python integration |
| Day-1 Anonymity & Hygiene | 15 / 15 | Zero leaks across all 64 files; clean `task.toml` |
| Real-BME-Systems Authenticity | 20 / 20 | Authentic C++11 rSPR/reroot engine + scDNA-seq probabilistic inference; `0.414 GiB` peak RSS |
| Fairness, Anti-Shortcut & Discrimination | 20 / 20 | `-i` 1-based verifier bug cleanly fixed; 5/5 controls fail; `>= 16.6%` oracle headroom |
| Native Harbor 0.28.0 Receipts | 15 / 20 (15/15) | Valid post-repair `oracle=1.0` (26/26) & `nop=0.0` (11/26), `exception_info: null`; -5 advisory deduction only because prior R0 `gpt-6.2-sol medium` cleared 25/26 cases so difficulty may require follow-up hardening after the clean solver re-run |
| **Total** | **95 / 100** | **APPROVED: `ready_for_luna`** |
