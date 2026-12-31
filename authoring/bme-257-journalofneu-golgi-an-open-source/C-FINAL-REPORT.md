# Role C Final Gate Adjudication Report

- **Task ID:** `bme-257-journalofneu-golgi-an-open-source`
- **Subdomain / Stack:** `T07_NRE` / `neuro-signal`
- **Final Status:** `finalized` (`sol62-medium-unsolved-0of1`, Round 1)
- **Quality Score:** `97 / 100`
- **Verified UTC:** `2026-12-31T09:43:13Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate (`gpt-6.2-sol medium`, Attempt 1)

- **Trial Directory:** `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-257-journalofneu-gol-r1-a1-1798709395/bme-257-journalofneu-golgi-an-op__qAUsTFd`
- **Execution Validity:** Clean end-to-end execution (`exception_info: null`, `reward_valid: true`, `rate_limited: false`, 51 turns, 32 command executions, 4,685 reasoning output tokens, 651.88s total elapsed; agent 382s, verifier 232.37s / 600s, batch 198.21s / 480s, peak RSS 473,144 KiB / 3,145,728 KiB). Zero Harbor/Docker/proxy errors.
- **Outcome:** `reward = 0.0` (`116/118` cases passed).
  - **Passed:** `integrity_and_contract` (4/4), `interface_probes` (6/6 in 6.58s, determinism 0.0 diff), `resource_gates` (2/2), 5 of 6 hidden regimes (`r0`, `r1`, `r2`, `r3`, `r5`), and 8 of 10 pooled/worst SLAs.
  - **Failed:** `r4_extreme_cuff_coupling` and 2 worst-regime SLAs:
    - `worst_drive`: `0.005814` vs limit `0.00380` (`-53.00%` headroom)
    - `worst_threshold`: `0.013473` vs limit `0.00846` (`-59.26%` headroom)
- **Root-Cause Verification (Genuine Algorithmic Complexity, Not a Task Bug):**
  - The solver implemented a genuine Schur-complement damped Gauss-Newton solver (`cuff_fit.py`) with linear assignment track matching, SVD artifact initialization, and monitor residual weighting, and verified it against custom synthetic stress tests and smoke probes.
  - Its failure localized specifically to `r4_extreme_cuff_coupling_prep_13` (`drive = 0.05435`, `threshold = 0.13803`, `curve = 0.03379` vs `~0.002–0.004` drive on other preparations).
  - Direct inspection of `r4_extreme_cuff_coupling_prep_13` in `tests/phantom_gen.py` confirmed well-posed, strictly in-bounds ground truth: `mix = [[0.7506, 0, 0.2494, 0], [0.5006, 0.2326, 0, 0.2667], [0, 0.882, 0, 0.118]]`, `gain ∈ [0.2255, 2.9163]`, `rho ∈ [9.53, 106.96]`, `tau ∈ [74.60, 342.71]`, only 1 completely missing track in epoch 0, and 27–29 available monitor pairs per epoch.
  - On the same preparation, the oracle achieved `drive = 0.00398`, `threshold = 0.01425`, `curve = 0.00828`, passing `r4_extreme_cuff_coupling` with `+28.81%` drive headroom (`0.002705` vs `0.00380`) and `+31.81%` threshold headroom (`0.005769` vs `0.00846`).
  - The solver failed because curved-fiber activating-function maxima (`max_s |d²Ve/ds²|` under `curvature=1.45`, simplex-boundary `mix`, and `gain_spread=0.52`) create non-convex local basins from active-node switching; `cuff_fit.py` initialized `mix` uniformly at `0.25`, used additive linear `gain` steps, never performed multi-bank pose restarts (unlike the oracle's `_choose_pose` corner checks + multiplicative log-gain updates), and locked into early block-0 artifact/relabeling estimates before pose convergence.

---

## 2. Absolute Final Gate — 2025–2026 Paper, Official Repo & Day-1 Anonymity

- **`paper.txt`:** Exists (`77,290` bytes / `76,567` chars `>= 14,000`), full text of *Journal of Neural Engineering* **23** (2026) 066010 (published 10 November 2026, DOI `10.1088/1741-2552/aeba17`).
- **`paper.pdf`:** Exists (`3,941,377` bytes, valid `%PDF-1.7`).
- **`upstream-repo/`:** Exists, pinned to `e973289d3091e0d2f699d9cec7ceb450912abba0` (`https://github.com/cellularsyntax/golgi`), with upstream `_taper`, `load_af`, `peak_af`, `branch_ids_present`, `compute_branch_recruitment`, `_coalesce_offtarget_recruitment`, and `compute_veraart_si` embedded on the frozen execution path.
- **`PROVENANCE.md`:** Exists (`3,764` bytes) with complete 2026 publication metadata and Paper Sections/Equations ↔ Upstream Repo Files mapping.
- **Zero Provenance & Anonymity Leaks in `tasks/bme-257-journalofneu-golgi-an-open-source/`:** Exhaustive regex scan across all 16 task files confirmed **0** leaks of paper title, authors, venue, DOI, repo/arXiv/bioRxiv/GitHub URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirror URLs (only standard FSF/GNU AGPL-3.0 notices in `environment/LICENSE`). Zero symlinks and zero archives in `tasks/`.
- **Verified Native Harbor Receipts:** Oracle `1.0` (`118/118`, `77.49s`, `gpu_required: false`), Nop `0.0` (`6/118`), `gpt-6.2-sol medium` `0.0` (`116/118`). Task files unmodified since `2026-12-31 17:15:43 +0800` (prior to all three Harbor runs).

---

## 3. Verdict

Approved and finalized as **`sol62-medium-unsolved-0of1`** with `C-FINAL-DGX.json` written.
