# Role C Independent Quality, Real-BME-Systems Authenticity & Anonymity Audit Report

**Task ID:** `bme-157-jamia-real-world-federated-learnin` (`T11_BHI`, stack: `neuro-signal`, `linux/arm64`, Round 1)  
**Verdict:** **`ready_for_luna`** — **Score: `96 / 100`** (0 real defects)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication year (`2025–2026`) | `seed_spec.json`: `pub_year = 2025` (JAMIA, DOI `10.1093/jamia/ocae259`) | PASS |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists (`63,105` bytes) | PASS |
| Valid `paper.pdf` | `authoring/.../paper.pdf` exists (`PDF document, version 1.7, 27 page(s)`, `2.1 MB`) | PASS |
| `PROVENANCE.md` mapping | Maps Paper Fig. 1, Table 1, Table 2 (Phases 4–5), Eq. 1, Eq. 2, and Tables A.1–A.7 directly to 5 official Kaapana/nnU-Net upstream files and their vendored counterparts, plus explicit scope-of-adaptation section | PASS |
| `upstream-repo/` pinned SHA | Exists at exact `HEAD = 0e968a059c4d4087ba6557bc528ee18b843acd4d`; all 5 cited upstream files verified on disk | PASS |
| Substantive critical-path integration | `environment/fedrad/` genuinely integrates vendored Kaapana (`KaapanaFederatedTrainingBase`, `nnUNetFederatedTraining`) and nnU-Net (`seg_check`, `ensemble`, `dice_evaluation`) code; `standalone_bypass` fails (`0.0`) on all 6 deployments | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)

- **Deep Regex Leak Scan** across `tasks/bme-157-jamia-real-world-federated-learnin/` (all 20 public files + `solution/` + `tests/`): **0 hits** for paper title substrings, all 20 author surnames, venue (`JAMIA`), DOI (`ocae259`), arXiv ID (`2405.09409`), URLs (`http://`, `https://`, `github`, `gitlab`, `arxiv`, `biorxiv`, `medrxiv`, `doi.org`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene:** `author_name = "BME-Bench"`, `category = "T11_BHI"`, `difficulty = "hard"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `verifier.timeout_sec = 1200.0`, `agent.timeout_sec = 3600.0`.
- **Workspace Cleanliness:** No task-root `README.md`, no private control scripts or authoring artifacts leaked into `tasks/`.
- **Immutability SHA-256 Match:** Confirmed `local_backend.py` (`2d389c4e...`), `CONTRACT.md` (`a6a4f9ff...`), and `run_smoke.py` (`a6d709dd...`) match `tests/verify_suite.py` byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Dockerfile (`environment/Dockerfile`):** Uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/PyTorch limits (`OMP/OPENBLAS/TORCH/MKL_NUM_THREADS=2`), requires no GPU (`needs_gpu = false`), runs 100% offline deterministically.
- **Genuine BME Systems Computation:** Not a stdin/stdout JSONL puzzle or black-box `model.fit()` wrapper. Executes an end-to-end offline multi-institutional federated 3D thoracic CT lung pathology segmentation platform (NIfTI harmonization/quarantine, privacy-constrained Round `-2` intensity/spacing fingerprinting, Fernet-authenticated encrypted `.tar` model exchange, FedAvg/FedDC aggregation under dropouts/stragglers/crash recovery, local specialization `Spec(FL)`, MONAI physical-spacing DSC/NSD@1mm/HSD[mm]/NAVE evaluation) coupled with causal site-local 3D nonrigid diffeomorphic (`J > 0`) respiratory CT tracking under sparse/gapped low-dose navigator planes and outlier correspondences.
- **Resource & Runtime Budget:** Peak RSS = `2.1704 GiB <= 3.0 GiB`, verify time = `61.14 s <= 1200.0 s` (**19.6×** margin).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Anti-Cheat (`solution/solve.sh`):** Writes strictly to editable modules under `/workspace/fedrad/`; leaves `local_backend.py`, `CONTRACT.md`, and `run_smoke.py` untouched; never reads `/tests/` or `/logs/`; uses general mathematical formulations (distinct respiratory basis/scales from Role B's independent generator).
- **Non-Leakage & Fairness:** `CONTRACT.md` specifies all physical coordinate conventions, unit bounds, hard invariants, exact metric formulas, tie rules, and 12 SLA upper limits without leaking closed-form solution recipes.
- **Fair Oracle Headroom (`>= 15%` required):** All 12 continuous SLAs achieve **`+17.50%` to `+27.68%`** headroom on the native Harbor oracle run (and `16.04%` to `27.68%` across Role A's dev + unseen seed suites).
- **Discrimination Controls (verified in `authoring/.../b-controls/r2_results/`):**
  - `harbor_nop`: **`0.0`** (`7/22`)
  - `standalone_bypass`: **`0.0`** (`37/47` — fails all 6 FL audit checks + 4/12 SLAs)
  - `decoupled_static`: **`0.0`** (`39/47` — fails all 8 respiratory/occupancy SLAs)
  - `strong_competent_baseline` (full oracle FL + 12-DOF IRLS affine + joint Gauss-Newton photometric shading tracker with temporal state): **`0.0`** (`40/47` — fails 4 competing axes / 7 of 12 SLAs across all 6 hidden regimes)
  - `strong_fl_standard`: **`0.0`** (`11/21`)
  - `r0_winner` (Round 0 archived strategy): **`0.0`** (`35/47` — Round 1 regression gate satisfied)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Verified Role B's actual Harbor 0.28.0 artifacts directly on disk (both post-date the latest `tasks/` modification at `2026-12-30 15:01:27` and share identical `task_checksum = 2118f589f7809a29e5ba8f84a1bb98aefb9b638d8fff9af40720e73cf5c58992`):

- **Oracle Receipt:** `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-157-jamia-real-world-federated-learnin-oracle/bme-157-jamia-real-world-federat__X5wSHoj`
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `finished_at: 2026-12-30T07:10:13.349228Z`
  - `verifier/results.json`: `47 / 47` passed across all 8 families (`integrity_and_immutability` 3/3, `unit_seg_check_hazards` 3/3, `unit_federation_crypto_and_agg` 4/4, `unit_ensemble_and_metrics` 3/3, `six_deployments_fl_and_audit` 12/12, `causal_respiratory_tracking` 6/6, `quantitative_sla_matrix` 12/12, `reproducibility_and_resources` 4/4); `elapsed_sec = 61.14 s`; `total_rss_gib = 2.1704 GiB`.
- **Nop Receipt:** `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-157-jamia-real-world-federated-learnin-nop/bme-157-jamia-real-world-federat__KcP8iHK`
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `finished_at: 2026-12-30T07:10:42.221240Z`
  - `verifier/results.json`: `7 / 22` passed; `elapsed_sec = 1.84 s`; `total_rss_gib = 1.7366 GiB`.

---

## 6. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md` (PASS)

1. **Physical MONAI Metrics, FN Penalties & Non-Chaining Tie Ranking (`tests/independent_metrics.py` L30–116 & `tests/verify_suite.py` L440–499 vs `CONTRACT.md` §4.4, §4.6):** Verified exact match for `compute_surface_dice(..., class_thresholds=[1.0], spacing=sp)`, `compute_hausdorff_distance(..., spacing=sp)`, empty-GT class omission, FN penalties `(0.0, 0.0, 260.0, 20.0)`, absolute tolerances (`1e-4` DSC/NAVE/rank, `1e-3` NSD, `0.01 mm` HSD; FN `1e-6`/`1e-4`), and non-chaining `<= 1e-12` tie grouping anchored to the best remaining value.
2. **Round `-2` Fingerprint Privacy & Pooling Accuracy (`tests/verify_suite.py` L111–171, L381–391 vs `CONTRACT.md` §2, §4.2, §4.6):** Verified exact match for UTF-8 JSON `indent=2, sort_keys=True <= 8192` bytes, zero `"v"` keys, max list length `512`, `mean` rel `<= 0.002`, `sd` rel `<= 0.005`, percentile mean rel `<= 0.015`, `mn`/`mx` abs `<= 0.01 HU`, `target_spacing` abs `<= 0.001 mm`.
3. **Causal Phase Isolation, Diffeomorphism & 6-Axis Cost Formulas (`tests/phase_worker.py`, `tests/verify_suite.py` L560–685, `tests/independent_metrics.py` L119–266 vs `CONTRACT.md` §5, §6):** Verified exact match on one-shot forked worker with single-threaded BLAS, SHA-256 read-only input array immutability, empty cwd, 45 s timeout, `|pull_mm| <= 8.0 mm`, exact `bytes` state `<= 4096 B`, unmodified `J(v) > 0` via `np.gradient(..., edge_order=1)`, exact 6-axis cost weighting (participating `1.0`, held-out S2/S3 `0.5/0.5`; cumulative occupancy `1/4, 1/4, 1/2`), and all 12 SLA inclusive upper limits.
4. **Exported Checkpoint Zero-Shot Reproduction & FedAvg/FedDC Units (`tests/verify_suite.py` L306–378, L870–895 vs `CONTRACT.md` §4.2, §4.6):** Verified exact alignment for non-mutation, positive-weight scalar intervals `(10.5, 19.5)` and `(12, 38)`, strict derangement, aggregation precedence, and exact `decode_segmentation_mask(predict_volume_probs(...))` reproduction of S2/S3 `FL_leave_out` masks.

---

## Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, Harbor receipt, and discrimination criteria are cleanly satisfied with **0 real defects**. Approved as **`ready_for_luna`** with score **`96 / 100`**.
