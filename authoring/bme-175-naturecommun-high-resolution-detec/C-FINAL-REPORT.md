# BME-Bench v1.0 — Role C Final Gate Adjudication Report

- **Task ID:** `bme-175-naturecommun-high-resolution-detec`
- **Subdomain / Stack:** `T05_CSB` / `compbio-gpu` (`gpu_required = false`, CPU-only deterministic execution)
- **Status:** `finalized`
- **Difficulty Label:** `sol62-medium-unsolved-0of1` (`gate_mode = sol62_medium_x1`, `round = 0`)
- **Audit Score:** `98 / 100`
- **Task Checksum (consistent across Oracle, Nop, and `gpt-6.2-sol medium`):** `1ae6d9c2b7f436f02fe9b5ff334a1877b4aa4d9153da16f0147a6f3ee58e2932`

---

## 1. Difficulty Gate Trial Adjudication (`openai/gpt-6.2-sol`, `medium`, Round 0)

- **Trial Directory:** `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-175-naturecommun-hig-r0-a1-1798606735/bme-175-naturecommun-high-resolu__BTckQiD`
- **Execution Validity:** **VALID** (`reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`).
  - Inspected `result.json`, `trial.log`, `agent/codex.txt` (202 JSONL lines, 0 infra/API/proxy errors), and `verifier/results.json`.
  - The solver executed `101` turns (`64` command executions reported by Harbor; `25,511` reasoning output tokens; `1386.39s` total wall time), read `CONTRACT.md` and starter modules, implemented Numba-accelerated `preprocessing.py` and `postprocessing.py`, built local synthetic stress suites (`/tmp/cn_sim.py`, `/tmp/cn_mixed.py`, `/tmp/cn_checks.py`), and explicitly noted in its final message that locally simulated high-dropout panels still exceeded the contract's shared-miss/breakpoint limits.
- **Verifier Breakdown (`87 / 89` checks passed, `155.47s <= 570s`, `530.94 MiB <= 3072 MiB`):**
  - Passed all `integrity_and_anti_bypass` (`6/6`), `boundary_and_determinism` (`3/3`), `resource_budget` (`3/3`), and 11 of 12 per-regime families.
  - Failed **2 genuine accuracy checks** (both on shared clonal event sensitivity):
    1. `pooled_sla / pooled_shared_miss`: `0.03751` (`484 / 12903`) vs limit `0.0294` (`headroom = -27.59%`), compared to Oracle `0.0190` (`+35.4%` headroom).
    2. `R12_coupled_adversarial_stress / R12_coupled_adversarial_stress_shared_miss`: `0.09148` (`87 / 951`) vs limit `0.0820` (`headroom = -11.56%`), compared to Oracle `0.0610` (`+25.6%` headroom).
  - Across all 12 regimes, `gpt-6.2-sol medium` exhibited systematically higher `shared_miss` than the Oracle (e.g., `+0.0392` in `R03_strong_locus_wave` and `+0.0305` in `R12_coupled_adversarial_stress`), reflecting the genuine statistical and computational-biology difficulty of jointly disentangling persistent single-homolog allelic dropout (`7.5%` retention), shared locus-level coverage waves, sparse heterozygous deserts, and partial/full clonal lineage sharing without over-suppressing true shared alterations.
- **Fairness / Bug Assessment:** Zero task bugs, zero grader discrepancies, and zero hidden traps. All limits and physical conventions are fully documented in `environment/CONTRACT.md`.

---

## 2. Native Harbor 0.28.0 Baseline Receipts

| Run | Task Checksum | Reward | Checks | Runtime | Peak RSS | Exception |
|---|---|---:|---|---:|---:|---|
| Oracle | `1ae6d9c2...932` | `1.0` | `89 / 89` | `53.28s` | `492.58 MiB` | `null` |
| Nop | `1ae6d9c2...932` | `0.0` | `2 / 4` | `0.77s` | — | `null` |
| `gpt-6.2-sol medium` (R0) | `1ae6d9c2...932` | `0.0` | `87 / 89` | `155.47s` | `530.94 MiB` | `null` |

---

## 3. Absolute Final Gate — 2025–2026 Provenance & Day-1 Anonymity Verification

- **Paper & Repo Provenance:** **PASS**
  - `paper.txt`: exists (`76,284` chars `>= 14,000`).
  - `paper.pdf`: exists (`3,349,476` bytes).
  - `upstream-repo/`: exists (`git rev-parse HEAD` = `8a68c6a61f50f283e38d7021a4d5b2ef4feae6a7`).
  - `PROVENANCE.md`: exists (`5,315` bytes), documents the 2025 *Nature Communications* (`16`, 5477, DOI `10.1038/s41467-025-60446-5`) paper and maps specific paper figures/methods/equations to upstream repository files.
- **Anonymity & Provenance Leak Scan (`tasks/bme-175-naturecommun-high-resolution-detec/`):** **PASS (`anonymity_clean = true`)**
  - Full recursive regex scan across all files in `tasks/bme-175-naturecommun-high-resolution-detec/` found **0 matches** for paper title/tool name, authors, venue, DOI/PMID, bioRxiv/GitHub/HTTP URLs, usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), `labdata`, `/data/shared`, or domestic mirror URLs.
  - Zero symlinks, `__pycache__`, `.pyc`, or stray `README.md` files in the task directory.

---

## 4. Final Verdict

Finalized as **`sol62-medium-unsolved-0of1`** (`status = "finalized"`, `score = 98`).
