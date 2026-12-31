# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-257-journalofneu-golgi-an-open-source`)

## Final Verdict: `ready_for_luna` — Score: `96 / 100` (0 real defects)

This task (`T07_NRE`, stack `neuro-signal`) passes every mandatory hard-reject gate: authentic 2026 *Journal of Neural Engineering* paper and pinned upstream repository grounding on the critical execution path, completely clean Day-1 anonymity, genuine peripheral-nerve stimulation bioelectric inverse modeling, mathematically verified fairness and contract fidelity across all 144 hidden preparations, strong baseline discrimination (5 failing controls including a joint Huber Schur-complement Gauss-Newton solver), and fresh native Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`, `0` exceptions).

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding Gate — **PASS**

- **Metadata (`seed_spec.json`)**: `pub_year = 2026`, *Journal of Neural Engineering* **23** (2026) 066010, DOI `10.1088/1741-2552/aeba17`, official repo `https://github.com/cellularsyntax/golgi`, pinned `head_sha = e973289d3091e0d2f699d9cec7ceb450912abba0`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-257-journalofneu-golgi-an-open-source/paper.txt`: **77,290 bytes** (`>= 14,000` chars), matches published 2026 full text.
  - `authoring/bme-257-journalofneu-golgi-an-open-source/paper.pdf`: Valid `PDF document, version 1.7, 21 page(s)` (`%PDF-1.7` header verified).
- **Upstream Repo & `PROVENANCE.md` Mapping**:
  - `upstream-repo/` exists with exact `git rev-parse HEAD == e973289d3091e0d2f699d9cec7ceb450912abba0`.
  - All 9 upstream files cited in `PROVENANCE.md` (`golgi/compute/solve_nerve_ci.py`, `golgi/conductivity/materials.py`, `paper_figs/validate_fiber.py`, `paper_figs/fig5_thresholds.py`, `paper_figs/new_human_steer_opt.py`, `paper_figs/new_human_tripole_sweep_build.py`, `golgi/pipeline/selectivity.py`, `paper_figs/new_human_sweep.py`, `paper_figs/rabbit_sweep_fem.py`) were verified present on disk.
  - Direct upstream code lineage verified on the critical execution path:
    - `environment/steering.py`: integrates `_taper` (`paper_figs/fig5_thresholds.py`) and `load_af` / `peak_af` (`paper_figs/new_human_steer_opt.py`).
    - `environment/selectivity.py`: integrates `branch_ids_present`, `compute_branch_recruitment`, `_coalesce_offtarget_recruitment`, and `compute_veraart_si` (`golgi/pipeline/selectivity.py`).
  - `tests/verifier.py` enforces exact SHA-256 immutability on `pipeline.py` and the upstream prefixes of `steering.py` and `selectivity.py`; Role B confirmed `standalone_bypass = 0.0` (`2/28` pass).

---

## 2. Day-1 Anonymity & Hygiene Check — **PASS**

- **Full Task Directory Scan (`tasks/bme-257-journalofneu-golgi-an-open-source/`)**:
  - Zero occurrences of paper title, authors, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, `golgi`, or `cellularsyntax` across `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`.
  - Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/LICENSE` contains only verbatim GNU AGPL-3.0-or-later text (`fsf.org` / `gnu.org/licenses`), and file headers in `steering.py` and `selectivity.py` properly attribute `Copyright (C) 2026 the upstream authors.` (preserving original collective mapping in private `PROVENANCE.md`).
- **`task.toml` Check**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and no `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Environment Gate — **PASS**

- **Biomedical Engineering Authenticity**: Genuine peripheral nerve cuff stimulation forward/inverse modeling grounded in the upstream platform:
  - 4-row × 5-column cylindrical cuff (`72°` cyclic pitch) with 4 displaced extracellular lead-field banks (`Ve` in mV/mA).
  - Cosine-tapered, Gaussian-smoothed second spatial derivative activating function (`load_af`) along curved 3D multi-fascicle trajectories (`[20%, 80%]` central initiation window).
  - Non-smooth max-over-nodes activating drive `D = max_n |AF_n @ (gain * pattern)|` coupled with Weiss–Lapicque strength–duration excitability (`D * T = rho * (1 + tau / width)`).
  - Joint multi-epoch inverse calibration of bank weights `mix (E, 4)`, contact transfer efficiencies `gain (E, 20)`, fiber rheobases `rho (F,)`, and chronaxies `tau (F,)` under unobserved zero-sum sweep offsets, fiber-directional spike-attribution outliers, and missing fiber-epoch blocks, transferring to withheld bipolar/guarded/distributed steering patterns and extrapolated pulse widths (`[35, 920] µs`) evaluated via branch recruitment and Veraart selectivity index.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, preserves default `root` user (verified `uid=0, euid=0`), sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and executes 100% offline deterministically.
  - Peak child RSS during full 144-preparation Harbor oracle verification is **`658.94 MiB`** (`<< 3072 MiB` limit).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate — **PASS**

- **Anti-Shortcut & Non-Leakage**:
  - Non-convex, non-smooth (active-node switching) coupled inverse problem with unobserved nuisance parameters (sweep offsets + directional spike-attribution errors) tested on withheld stimuli; not self-fuzzable or KKT self-certifiable.
  - `CONTRACT.md` specifies exact interfaces, physical model, units, bounds, normalizations, evaluation formulas, and all 10 unrounded SLA ceilings without leaking closed-form solver recipes.
  - `solution/solve.sh` + `solution/inverse.py` + `solution/fiber.py` do not read `/tests/` or any external data; `solve.sh` cleanly appends implementations after `def calibrate(` and `def excitability(`.
- **Discrimination (`B-REPORT.md`)**:
  - All 5 independent wrong controls score `0.0`: `nop` (`3/28`), `standalone_bypass` (`2/28`), `decoupled_static` (`155/177`), `decoupled_2stage` (`155/177`), and the strong competent joint Schur-complement Gauss-Newton Huber baseline `huber_joint` (`163/177`, failing all 10/10 SLA ceilings and 4/12 regimes).
  - Role B's independent blind principled solver passes `177/177` (`reward = 1.0`, `+14.23%` to `+21.13%` headroom).
- **Oracle Headroom**: All 10 continuous SLAs sit cleanly in **`+15.27%` to `+23.93%`** (strictly `>= 15%` headroom on every metric), with zero flaky timing/host-load microbenchmarks (`77.3s` vs `600.0s` timeout, `7.76×` margin).

---

## 5. Native Harbor 0.28.0 Receipts & Independent Ground-Truth Spot-Checks — **PASS**

- **Verified Harbor 0.28.0 Receipts** (both strictly newer than the latest task file mtime `tests/hidden_phantoms.py`):
  - **Oracle** (`synth/b-verify-jobs/bme-257-journalofneu-golgi-an-open-source-oracle/bme-257-journalofneu-golgi-an-op__D7ZztKC`):
    - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `verifier_result.rewards.reward = 1.0`.
    - `verifier/results.json`: `177/177` pass (`0` fail), elapsed `77.3s` (`pipeline_elapsed_sec = 68.116s`), `peak_rss_mib = 658.94`, all 15 families (`contract_and_anti_bypass`, `execution_and_resources`, 12 regimes, `sla_summary`) executed and passed.
    - Headroom: `drive_pooled +17.99%`, `drive_worst +16.05%`, `threshold_pooled +18.40%`, `threshold_worst +23.83%`, `miss_pooled +15.27%`, `miss_worst +23.92%`, `false_pooled +19.35%`, `false_worst +23.93%`, `curve_pooled +15.76%`, `curve_worst +21.86%`.
  - **Nop** (`synth/b-verify-jobs/bme-257-journalofneu-golgi-an-open-source-nop/bme-257-journalofneu-golgi-an-op__2HA2iUP`):
    - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `verifier/results.json`: `3/28` pass (`25` fail), elapsed `5.007s`.
- **Independent Ground-Truth Spot-Checks** (executed offline inside `bmebench-base-neuro-signal:arm64` with `--network none`):
  1. **Immutability SHA-256 Hashes**: `EXPECTED_PIPELINE_SHA256`, `EXPECTED_STEERING_PREFIX_SHA256`, and `EXPECTED_SELECTIVITY_PREFIX_SHA256` in `tests/verifier.py` match the exact bytes of `environment/pipeline.py`, `environment/steering.py`, and `environment/selectivity.py`.
  2. **Forward Operator Equivalence**: `tests/hidden_phantoms.py` (`ref_load_af`, `ref_drives`, `ref_thresholds`, `ref_summarize`) matches `environment/steering.py` and `environment/selectivity.py` to `< 1e-13` (and exact boolean equality on activation arrays).
  3. **All 144 Hidden Preparations vs `CONTRACT.md`**: Verified across all 12 regimes × 12 preparations that shapes, dtypes (`float64`/`int64`), diameter bounds `[2.5, 15]`, calibration width bounds `[48, 620]`, test width bounds `[35, 920]`, balanced current patterns (`+1`/`-1`), positive finite measured thresholds, truth parameter bounds/normalizations, and non-empty activation/selectivity classes hold 100%, with exact `0.0` truth self-score on all 5 metrics and exact match of all 10 SLA limits between `tests/hidden_phantoms.py` and `environment/CONTRACT.md`.

---

## Audit Score Breakdown

| Criterion | Score | Notes |
|---|---:|---|
| Paper (2026) & Official Repo Grounding + Upstream Integration | 20 / 20 | Full PDF/text + pinned commit + 9 mapped files + critical-path integration |
| Day-1 Anonymity & `task.toml` Hygiene | 15 / 15 | Zero provenance/local/mirror leaks; clean `task.toml` |
| Real-BME-Systems Authenticity & Container Compliance | 20 / 20 | Authentic cuff stimulation inverse problem; root user; 659 MiB RSS; offline |
| Fairness, Contract Precision & Oracle Headroom (`>= 15%`) | 20 / 20 | 144/144 contract invariants verified; `+15.27%` to `+23.93%` headroom |
| Anti-Shortcut, Baseline Discrimination & Harbor 0.28.0 Receipts | 21 / 25 | 5 failing controls incl. strong joint Huber baseline; fresh `oracle=1.0`, `nop=0.0` |
| **Total** | **96 / 100** | **0 real defects — Approved `ready_for_luna`** |
