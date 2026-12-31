# Role C Final Gate Adjudication Report — `bme-293-miccai-scribbledose-scribble-guide`

- **Task ID**: `bme-293-miccai-scribbledose-scribble-guide`
- **Subdomain / Stack**: `T10_TDST` / `physics-robotics` (CPU, `gpus = 0`, `bmebench-base-physics-robotics:arm64`)
- **Final Status**: **`finalized`** (`sol62-medium-unsolved-0of1`, round `0`, score `97/100`)
- **Verified UTC**: `2026-12-31T10:33:00Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Adjudication (`gpt-6.2-sol medium`)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-293-miccai-scribbled-r0-a1-1798712406/bme-293-miccai-scribbledose-scri__pSEvPy3`
- **Execution Integrity**: **VALID** (`reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`).
  - Agent executed **54 shell commands** across **78 turns** (`18,735` output tokens, `5,151` reasoning tokens, `677.57 s` total elapsed), cleanly inspected `CONTRACT.md` and the frozen pipeline, wrote a complete 3D CT sparse-scribble segmentation + two-resolution exact-adjoint Nesterov inverse dose planner, built a 78-phantom local validation harness, and passed `smoke.py`, frozen-prefix integrity, and determinism checks.
  - Verifier completed cleanly in **87.019 s** (`<= 570.0 s`) with **1353.14 MiB** combined peak RSS (`<= 3072.0 MiB`).
- **Verifier Outcome (`210 / 212` checks passed)**:
  - `F00_integrity_and_contract`: **7 / 7 PASS** (`frozen_files_pre`, `public_smoke_cli`, `worker_startup`, `smoke_shape_worker`, `determinism_and_order_invariance`, `frozen_files_post`, `resource_budget`).
  - All **192 / 192 individual hidden cases** satisfied every hard case constraint (`max_dose <= 1.30`, `O mean <= 0.125`, `D95 >= 0.745`, `mean_T > mean_O`, stroke argmax match).
  - `F13_pooled_sla`: **PASS** across all 5 pooled ceilings (`structure = 0.0360 <= 0.073`, `cold = 0.0217 <= 0.035`, `hot = 0.0138 <= 0.0318`, `organ = 0.0983 <= 0.151`, `spill = 0.6584 <= 0.67`).
  - **2 / 12 regimes FAILED exclusively on normal-tissue `spill` (`<= 0.725`)**:
    - `R04_small_compact` (elevated surface-to-volume ratio): `spill = 0.7398 > 0.725` (oracle: `0.5964`, 17.7% headroom).
    - `R12_combined_compound` (abutment + bias + distractors + noise + sparse strokes): `spill = 0.7432 > 0.725` (oracle: `0.5953`, 17.9% headroom).
- **Root-Cause Diagnosis (Genuine Radiotherapy Pareto Tradeoff, Zero Task/Grader Bug)**:
  - In `guidance.py`, `gpt-6.2-sol medium` imposed an explicit 4.3 mm exterior margin band around the target (`near_target <= 4.3`) pulling background dose toward `0.87` while applying only weak background spill regularization (`spill_weight = 0.024`).
  - Because `CONTRACT.md` defines `spill = sum(d^2 over B) / |T|`, that exterior margin drove `spill` `+0.10` to `+0.15` higher than the oracle on every regime (`0.6584` pooled vs oracle `0.5449`), over-optimizing `hot` (`0.0138` vs oracle `0.0236`, ceiling `0.0318`) at the expense of conformity on high surface-to-volume (`R04`) and compound-degradation (`R12`) geometries.
  - Every metric formula, fixed operator, and ceiling was explicitly documented in `CONTRACT.md`, and the oracle passes all 212/212 checks with `>= 17.74%` worst-regime headroom across all 5 axes.

---

## 2. Native Harbor Preflight Receipts (Oracle & Nop)

- **Oracle** (`bme-pf-bme-293-miccai-scribbledose-sc-ora-r0`): `reward = 1.0`, `212/212` passed, `49.52 s`, `1354.95 MiB` peak RSS, `0` exceptions.
- **Nop** (`bme-pf-bme-293-miccai-scribbledose-sc-nop-r0`): `reward = 0.0`, `15.012 s`, `1310.96 MiB` peak RSS, `0` exceptions.

---

## 3. Absolute Final Gate — Paper Grounding, Official Repo & Day-1 Anonymity

- **2025–2026 Full-Text Paper & Upstream Repo**:
  - `paper.txt`: **27,881 chars** (`28,160` bytes, `>= 14,000` chars).
  - `paper.pdf`: **992,423 bytes** (10-page PDF, *ScribbleDose: Scribble-Guided Dose Prediction in Radiotherapy*, MICCAI 2026 / arXiv:2605.11555v2).
  - `upstream-repo/`: verified git checkout at `HEAD 8d41857c478d42b55a192b273579c76e8d4a0364` (`https://github.com/icherishxixixi/scribbledose`).
  - `PROVENANCE.md`: present with explicit section/equation/figure ↔ upstream file ↔ task module mapping (`PrototypeHead3D`, 3D Sobel/Gaussian boundary priors, multi-scale `Guidance`).
- **Provenance & Anonymity Hygiene (`tasks/bme-293-miccai-scribbledose-scribble-guide/`)**:
  - Zero provenance leaks (paper title, authors, venue, DOI, arXiv/GitHub URLs) across all agent-visible files (`instruction.md`, `task.toml`, `environment/**`), `solution/**`, and `tests/*.py` / `tests/test.sh`. (Upstream MIT `LICENSE` notice is retained verbatim solely in private `tests/LICENSE`, invisible to the agent, matching BME-Bench legal-compliance convention.)
  - Zero local/infra anonymity leaks (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirror URLs) and zero symlinks inside `tasks/bme-293-miccai-scribbledose-scribble-guide/`.

---

## 4. Verdict

Finalized as **`sol62-medium-unsolved-0of1`** with `C-FINAL-DGX.json` written and validated.
