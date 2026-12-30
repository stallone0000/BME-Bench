# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 2)

- **Task ID**: `bme-153-genomeresear-scistree2-enables-lar`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`linux/arm64`, 2 CPUs, 4096 MiB RAM, `allow_internet = false`)
- **Audit Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`** (`0` defects)

---

## 1. Iron Law: Full-Text 2025–2026 Paper & Official Repo Grounding

| Criterion | Finding | Status |
|---|---|---|
| Publication Year | `pub_year = 2025` (*Genome Research*, DOI `10.1101/gr.280542.125`) | **PASS** |
| Full-Text Paper Artifacts | `paper.pdf` valid `%PDF-1.5` (`90,997` bytes) and `paper.txt` (`15,168` chars $\ge 14{,}000$) exist on disk via symlink to prefetched source | **PASS** |
| Provenance Mapping | `PROVENANCE.md` maps concrete paper formulations/algorithms (IS MLE objective, $O(mn^2)$ 1-rSPR DP tables, B&B pruning, ancestral SPR, subtree re-rooting, NJ/NNI, scDNA-seq read likelihoods) to exact upstream repo files and anonymized workspace paths | **PASS** |
| Official Upstream Repo | `upstream-repo/` exists with exact `HEAD == a11dd47149e14ae585a20d0f19aad323605efa26` matching `seed_spec.json` | **PASS** |
| Critical-Path Source Integration | `environment/src/` contains 44 C++ files (32 exact shared upstream filenames + anonymized `Clt*` modules) and `environment/clt_infer/` mirrors upstream Python utilities; Role B live interception + reversed-caterpillar substitution proves `standalone-bypass == 0.0` | **PASS** |

---

## 2. Day-1 Anonymity, Zero Provenance Leak & Hygiene Audit

- **Automated Regex Scan across entire `tasks/bme-153-genomeresear-scistree2-enables-lar/`** (covering `instruction.md`, `task.toml`, `environment/**` including uncompressed `.npz` contents, `tests/**`, and `solution/**`): **0 hits** for paper title, author names (`Haotian Zhang`, `Yiming Zhang`, `Teng Gao`, `Yufeng Wu`), venue (`Genome Research`), DOI (`10.1101/gr.280542.125`), upstream repo/identifiers (`scistree`, `scist*`, `yufengwudcs`, `haz19024`, `uconn.edu`), GitHub/GitLab/arXiv/bioRxiv URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `allow_internet = false`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 1500.0`, `agent.timeout_sec = 3600.0`.
- **No Stray Files**: Only `environment/`, `instruction.md`, `solution/`, `task.toml`, and `tests/` exist under `tasks/bme-153-genomeresear-scistree2-enables-lar/` (no `README.md`, no controls).

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Computational Biology Pipeline**:
  1. **Native C++ Phylogeny Engine (`/workspace/src/clt_engine`)**: Rooted infinite-sites MLE over up to `400 × 820` probability matrices with missing-data handling, $O(mn^2)$ rooted-SPR + ancestral SPR + branch-and-bound pruning + subtree re-rooting (`CltLocalSearch.{hpp,cpp}`), certified against exact §3.3 log-likelihoods and `.genos.imp` imputations.
  2. **End-to-End scDNA-seq Atlas Reconstruction (`clt_infer.cli`)**: Coupled EM per-cell ADO, WGA Beta-Binomial overdispersion, subclonal copy-number allelic skew, per-site error hotspots & pure wild-type paralog artifacts, rare subclones, and depth-matched 4-chromosome diploid doublet decomposition invoking `clt_engine` on the critical path.
  3. **Causal Dual-Fraction Serial Plasma Monitoring (`clt_infer.monitor`)**: Online panel lock (32 sites) + finite 3-aliquot reagent budgeting across two plasma fractions (`a = 0.56` vs `a = 0.24`) tracking an index lesion amidst an independently switching background lesion over 96 series × 12 draws per atlas (`20,736` total updates), with irreversible committed burden updates and late-draw (draws 9–12) ceilings.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, builds `/workspace/src/clt_engine` cleanly offline via `make`, and stays well under resource limits (`0.351 GiB` peak child RSS $\le 3.0\text{ GiB}$).
- **Solution Integrity (`solution/solve.sh`)**: Zero references to `/tests`, `/logs/verifier`, `verify_all`, or `reward.txt`; implements authentic C++ rSPR/re-rooting, coupled EM scDNA-seq statistical inference, and laminar-signature stratified particle filtering for serial plasma monitoring.

---

## 4. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Verified Role B's actual Harbor 0.28.0 artifacts and confirmed **0 task files** were modified after the oracle run (`2026-12-30 15:12:14`):

| Harbor Job | Trial ID | `exception_info` | `reward.txt` | Checks Passed | Key Metrics |
|---|---|---|---|---:|---|
| `bme-153-genomeresear-scistree2-enables-lar-oracle` | `bme-153-genomeresear-scistree2-e__N2Z3gSB` | `null` | **`1.0`** | `70 / 70` (all 8 families `F1`–`F8`) | `total_verify_sec = 146.306 s` (`10.25×` margin vs `1500 s`), `direct.aggregate_sec = 25.204 s` ($\le 240\text{ s}$), `serial_max_session_sec = 2.867 s` ($\le 120\text{ s}$), `peak_child_rss_gib = 0.351` ($\le 3.0\text{ GiB}$) |
| `bme-153-genomeresear-scistree2-enables-lar-nop` | `bme-153-genomeresear-scistree2-e__7yV6mBV` | `null` | **`0.0`** | `40 / 70` (`30` failed) | Fails `F3`, `F4` (`10/11`), `F5` (`4/9`), `F6` (`10/10`), `F8` (`5/7`) |

---

## 5. Anti-Shortcut, Fairness & Control Discrimination Audit

- **No Algorithm Leaks / Non-Triviality**: `CONTRACT.md` defines physical generative models, interfaces, hard invariants, metrics, and thresholds without leaking solver recipes; problem is neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem.
- **Exact Contract Alignment & Fair Oracle Headroom**: Programmatic AST check verified all **27 continuous SLA limits**, all **4 serial regimes**, `A_SHARES = (0.56×4, 0.24×4)`, and `MAX_REPLY_BYTES = 65536` in `tests/verify_all.py` and `tests/serial_harness.py` match `CONTRACT.md` verbatim. Every single one of the **27 continuous SLA axes** meets `>= 15%` fair oracle headroom even under the stricter `1 - limit/obs` convention for lower-bounded metrics (minimum headroom: `direct.pooled_advantage = 15.77%` (`0.21369` vs `>= 0.180`; `18.72%` relative to limit); next lowest: `direct.pooled_native_tree = 17.71%`, `direct.min_advantage = 17.94%`, `atlas.max_tree = 20.12%`, `serial.Slow turnover.influx = 20.47%`; up to `53.8%`).
- **Wrong-Control & Prior-Round Discrimination Verified in `b-controls/`**:
  - `nop` (Harbor): `40/70`, `reward = 0.0`.
  - `r2-ctrl2-bypass`: `34/70`, `reward = 0.0` (caught by `F2 :: caterpillar_substitution_dependence` + `F3, F4, F5, F6, F8`).
  - `r2-ctrl3-decoupled`: `43/70`, `reward = 0.0` (fails `F4, F5, F6, F8`).
  - `r2-ctrl4a-strong-kf` (bug-free competent 2-lesion SVD Kalman filter on full oracle atlas): `65/70`, `reward = 0.0` — fails all 4 serial regimes + Pooled (`0.252 / 0.181 / 0.205` vs `<= 0.164 / 0.112 / 0.125`).
  - `r2-ctrl4b-strong-pair` (inspected source: bug-free competent 2-lesion $n \times n$ discrete-founder Bayesian filter with exact `a=0.56/0.24`, A-optimal panel, stock-paced selection on full oracle atlas): `65/70`, `reward = 0.0` — fails all 4 serial regimes + Pooled (`0.203 / 0.131 / 0.158` vs `<= 0.164 / 0.112 / 0.125`).
  - `r2-ctrl5-r1-winner` (Round 1 winning single-lesion strategy on full oracle atlas, matching `HARBOR-SOL62M-R1.json` and corroborated by Role A's exact archived `r1_winner` trajectory replay `reward = 0.0`): `65/70`, `reward = 0.0` — fails all 4 serial regimes + Pooled (`0.332 / 0.243 / 0.245`).

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Exact §3.3 Infinite-Sites Likelihood & `.genos.imp` Certificate** (`verify_all.py:114-142, 187-230` vs `CONTRACT.md §3.2, §3.3, §6.1`): Clamping to `[1e-5, 1-1e-5]`, clade maximization over all leaves + internal nodes including root, imputation likelihood sum, infinite-sites clade/empty check, and tolerance `max(0.01, 1e-5 * abs(ll_exact))` match `CONTRACT.md` verbatim.
2. **Live `clt_engine` Interception & Reversed-Caterpillar Substitution** (`verify_all.py:372-468, 742-828` vs `CONTRACT.md §6.1`): Verifies qualifying `HAPLOID` call $\ge \lfloor 0.5m\rfloor \times \lfloor 0.8n\rfloor$ on clean cohort (`--threads 1 --seed 7`), swaps in a valid reversed input-order caterpillar with exact §3.3 LL/imputation, restores the binary atomically in both `finally` and `test.sh` `trap cleanup EXIT`, and verifies final proper clades change. Exact match.
3. **Serial Two-Lesion Dual-Fraction Simulator & Reagent Depletion** (`serial_harness.py:13-22, 190-276`, `verify_all.py:1209-1256` vs `CONTRACT.md §5.1–§5.3, §6.3`): Initializations (`mean_G`, `mean_H`), switching (`switch` and `0.30`), state recurrences (`x`, `z`, `u` with `0.22`/`0.78`), fraction shares (`0.56` pos 0–3, `0.24` pos 4–7), 3-aliquot depletion on request even under 6% measurement drop (`D=0`), calibration ranges (`[0.0005, 0.011]`, `[2600, 8200]`), committed `b`/`y`, late draws `9..12`, pooled MSE-then-sqrt aggregation, SHA-256 file immutability, and byte-identical replay all match `CONTRACT.md` verbatim.
4. **scDNA-seq Generative Model & 8-Cell Boundary Check** (`generators.py:134-156, 400-519` vs `CONTRACT.md §2, §4.2, §6.1`): Exact 4-chromosome doublet dropout (`min(0.45, delta/2)` conditional on $\ge 1$ surviving), depth-matching to singlets, and 8-cell 2-clade boundary fixture (`1200/1200` vs `2000/10`, `0/0` uncovered, `1500` pure ref/alt) match `CONTRACT.md` verbatim.

---

## 7. Final Decision

All mandatory audit gates pass with **0 defects** and **score = 96 / 100**. Approved as **`ready_for_luna`**.
