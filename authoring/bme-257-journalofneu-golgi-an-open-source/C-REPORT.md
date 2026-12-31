# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1)

**Task ID:** `bme-257-journalofneu-golgi-an-open-source` (`T07_NRE`, `neuro-signal`)  
**Verdict:** `ready_for_luna`  
**Audit Score:** `97 / 100`  
**Defects:** `0`

---

## 1. Iron Law — 2025–2026 Paper & Official Repo Grounding + Day-1 Anonymity

| Check | Evidence | Status |
|---|---|---:|
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2026`, *Journal of Neural Engineering* **23** (2026) 066010, DOI `10.1088/1741-2552/aeba17` | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) & valid `paper.pdf` | `paper.txt` = `77,290` bytes; `paper.pdf` = `3,941,377` bytes, valid PDF 1.7 (21 pages) | PASS |
| `PROVENANCE.md` Paper-to-Repo Mapping | Concrete mapping of §§2.2–2.5, 3.1–3.6, 4.1, Figs 3–8 & S8/S17 to 9 pinned upstream files; all 9 files verified present in `upstream-repo/` | PASS |
| `upstream-repo/` Checkout & `head_sha` | `git rev-parse HEAD` = `e973289d3091e0d2f699d9cec7ceb450912abba0` (exact match to `seed_spec.json` & `PROVENANCE.md`), remote `https://github.com/cellularsyntax/golgi` | PASS |
| Upstream Source on Critical Execution Path | `environment/steering.py` embeds `_taper` (`paper_figs/fig5_thresholds.py`), `load_af` & `peak_af` (`paper_figs/new_human_steer_opt.py`); `environment/selectivity.py` embeds `branch_ids_present`, `compute_branch_recruitment`, `_coalesce_offtarget_recruitment`, `compute_veraart_si` (`golgi/pipeline/selectivity.py`). Frozen prefixes enforced by SHA-256 in `tests/grade.py`; `standalone_bypass` verified `0.0`. | PASS |
| Day-1 Anonymity & Zero Provenance Leaks | Regex scan across all of `tasks/bme-257-journalofneu-golgi-an-open-source/` found **0** leaks of paper title, authors, venue, DOI, arXiv/bioRxiv, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). Zero symlinks or archives in `tasks/`. | PASS |
| `task.toml` Hygiene | `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0` | PASS |

---

## 2. Real-BME-Systems Authenticity Gate

- **Domain Computation:** Authentic peripheral nerve stimulation (PNS) recruitment modeling — 3D curved fascicular trajectories inside a 4-row × 5-column cuff, cosine-tapered and Gaussian-smoothed extracellular potential $V_e$, nested arc-length spatial derivatives ($AF = d^2 V_e / ds^2$ restricted to the central 20–80% segment), linear superposition across 4 displaced pose banks and per-contact transfer efficiencies, charge-balanced bipolar/guarded/distributed current-steering waveforms, Lapicque-Weiss strength-duration activation ($D \cdot T = \rho(1 + \tau / w)$), and Veraart branch selectivity across a 17-point log-spaced amplitude grid.
- **Inverse Problem Depth:** Coupled nonlinear multi-epoch calibration jointly recovering cuff pose mixtures (`mix`), contact coupling efficiencies (`gain`), and shared fiber excitability (`rho`, `tau`) under blockwise within-pool spike-sorter relabeling ($\pi[e,b]$), width-correlated rank-1 differential recording artifacts ($h_f z_j$), common sweep delivery errors ($a_j$) with partially-available faulted differential current-monitor readbacks, asymmetric bursty spike-sorting errors ($q_{f,j}$), and missing fiber-epoch tracks. Neither an offline JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene:** `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, executes 100% offline deterministically, and peaks at `472,316 KiB` (`461 MiB` << `3 GiB` limit).

---

## 3. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-Shortcut:** Non-convex active-node max operator (`np.maximum.reduceat`), discrete within-pool block permutations, bilinear rank-1 artifact, and heavy-tailed directional outliers prevent convex KKT shortcuts or brute-force self-fuzzing. `CONTRACT.md` specifies only the forward/measurement model, API, metrics, and limits without leaking closed-form solver recipes.
- **Solution Cleanliness:** `solution/solve.sh` patches `steering.py` and `selectivity.py` strictly from `^def (calibrate|excitability)(` onward, leaving frozen prefixes byte-identical; `solution/inverse.py` and `solution/fiber.py` contain zero references to `/tests/` and execute deterministically (`0.0` max repeat diff on all 4 arrays).
- **Direct Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`):**
  1. **Frozen SHA-256 Digests (`grade.py`):** Verified directly against `environment/` on disk — exact matches for `pipeline.py` (`9777b615...`), `smoke.py` (`fe35c0ab...`), `steering.py` prefix before `def calibrate(` (2,236 B, `5d1e3667...`), and `selectivity.py` prefix before `def excitability(` (5,703 B, `ac6d74c6...`).
  2. **Forward Operator & Recording Model (`phantom_gen.py`):** `load_af_ref`, `drives_ref`, and `thresholds_ref` match `steering.py`/`selectivity.py` and `CONTRACT.md` verbatim. Block-0 permutations are strictly identity (`b in range(1, 4)` only), missingness is applied in fiber space before permutation so missing readings travel with the track, `a`, `h`, and `z` are exact zero-mean before masking, and `monitor[e, k] = a[e, 2k+1] - a[e, 2k] + N(0, 0.012)` plus sparse signed faults — all 100% consistent with `CONTRACT.md`.
  3. **Evaluation Metrics & SLAs (`grade.py`):** All 5 metric formulas (`Drive`, `Threshold`, `Miss`, `False`, `Curve` with unclipped `np.geomspace(0.025, 6.4, 17)` and `R0+R1 >= 0.4` selectivity mask), both worst-regime activation priorities (`(2m+f)/3`, `(m+2f)/3`), and all 10 unrounded SLA ceilings match `CONTRACT.md` verbatim. Non-degenerate denominators are asserted during phantom generation.
  4. **Stress Probe & Immutability (`probe_runner.py` & `phantom_gen.py`):** `probe2_stress` includes extra missing tracks and a sweep with `51 >= 40` missing slots, verifies byte-level immutability of `study`, `bank`, `offsets`, `peak`, uncompressed NPZ `<= 65536` bytes, and repeat determinism `<= 1e-9`.
- **Fair Oracle Headroom:** All 10 continuous SLAs achieve `+18.64%` to `+28.81%` headroom (`>= 15%` required; minimum `+18.64%` on `pooled_false`, maximum `+28.81%` on `worst_drive`).
- **Role B Discrimination Controls (`6/6` Fail `0.0`):** Verified JSON receipts in `b-controls/` from end-to-end execution through `/tests/test.sh`:
  - `nop`: `0.0` (`6/118`)
  - `standalone_bypass`: `0.0` (`107/118`, fails integrity + all 6 regimes + 10 SLAs)
  - `decoupled_static`: `0.0` (`108/118`, fails all 6 regimes + 10 SLAs)
  - `r0_winning_strategy` (archived Round 0 winning strategy from `HARBOR-SOL62M-R0.json`): `0.0` (`108/118`, pooled Drive `0.226`, pooled Threshold `0.345`, fails all 6 regimes + 10 SLAs)
  - `strong_competent_2stage`: `0.0` (`108/118`, pooled Drive `0.0296`, pooled Threshold `0.0433`, fails all 6 regimes + 10 SLAs)
  - `strong_oracle_arch_huber`: `0.0` (`111/118`, fails `r1`, `r2`, `r4` + 7/10 SLAs)

---

## 4. Verified Native Harbor 0.28.0 Receipts

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-257-journalofneu-golgi-an-open-source-{oracle,nop}` (both executed at `2026-12-31T09:15:44Z–09:17:55Z`, strictly after the final task file timestamp `2026-12-31 17:15:43+08:00`):

- **Oracle (`bme-257-journalofneu-golgi-an-op__FLsomXd`):**
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `118/118` passed across all 10 families (`integrity_and_contract` 4/4, `interface_probes` 6/6 in `2.624s` / `128,844 KiB`, 6 hidden regimes × 16 preps = 96/96, `pooled_and_worst_slas` 10/10, `resource_gates` 2/2: batch `62.397s` / `480s`, peak RSS `472,316 KiB` / `3,145,728 KiB`, total `77.486s` / `600s`).
- **Nop (`bme-257-journalofneu-golgi-an-op__Tgn35mh`):**
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `6/118` passed (integrity + total time only; starter raises `NotImplementedError`).

---

## 5. Final Decision

All authenticity, provenance, anonymity, fairness, discrimination, and native Harbor 0.28.0 verification gates pass with **0 defects** and **97/100** quality score. Approved as **`ready_for_luna`**.
