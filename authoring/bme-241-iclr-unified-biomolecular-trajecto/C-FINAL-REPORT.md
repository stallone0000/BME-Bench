# Role C Final Gate Adjudication Report

**Task ID**: `bme-241-iclr-unified-biomolecular-trajecto`  
**Theme / Stack**: `T05_CSB` / `compbio-gpu` (`cpus=2`, `memory_mb=4096`, `gpus=0`, `gpu_required=false`)  
**Round**: `2`  
**Status**: **`finalized`**  
**Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode = sol62_medium_x1`)  
**Score**: **`96 / 100`**  
**Verified UTC**: `2026-12-31T07:38:00Z`

---

## 1. Native Harbor 0.28.0 Execution & Failure Validity (`gpt-6.2-sol medium`)
- **Trial**: `synth/harbor-jobs/bme-sol-bme-241-iclr-unified-bio-r2-a1-1798701733/bme-241-iclr-unified-biomolecula__gjANqUQ`
- **Checksum Consistency**: `task_checksum = ec78fe18523b330e394f1877254e6d1fcf21b36536e80aa3334f45f4be9b1263` matches both the verified native Harbor oracle (`reward = 1.0`, `233/233`, `35.62 s`) and nop (`reward = 0.0`, `4/10`, `1.37 s`) receipts identically, and all three runs postdate the latest task file mtime (`2026-12-31T07:07:57Z`).
- **Infra & Execution Validity**: `exception_info = null`, `rate_limited = false`, `reward_valid = true`, `0` error events in `agent/codex.txt`. The solver (`openai/gpt-6.2-sol`, `reasoning_effort=medium`, `codex 0.179.0`) ran 68 turns / 24 completed shell commands (`8,783` reasoning output tokens, `26,551` total output tokens, `827.45 s` wall time), inspected all workspace files, authored a `35.4 KB` helper module `bundle_recovery.py`, wired `INTERP_MATCHER.recover`, and validated `smoke.py`, input immutability, repeatability, and prefix preservation.
- **Verifier Outcome (`reward = 0.0`, `198/233` pass, `35/35` accuracy SLAs fail)**:
  - **Passed (`198/198`)**: `integrity` (`3/3`), `interface_smoke` (`1/1`), all per-case execution/operator-agreement/steric/bond/rigid-chain checks across `R0..R5` (`192/192`), `determinism_and_resources` (`2/2`: exact repeat `max_dv=0.0, max_dden=0.0`, `peak_rss_mib=587.0 <= 3072.0`, `elapsed_sec=176.10 <= 600.0`).
  - **Failed (`35/35` SLAs — all 5 pooled + all 30 regime×metric cells)**:
    - `obs_frame`: `1.5351 Å` vs `0.405` (`-279.02%`)
    - `fast_motion`: `0.9279 Å` vs `0.323` (`-187.26%`)
    - `quiet_motion`: `0.2798 Å` vs `0.185` (`-51.25%`)
    - `contact_dist`: `0.4729 Å` vs `0.244` (`-93.79%`)
    - `chain_gaps`: `0.3943 Å` vs `0.298` (`-32.31%`)
- **Root-Cause Fairness Diagnosis**: Failure is 100% genuine modeling/algorithmic error, with zero task or grader bugs. `CONTRACT.md` Step 4 explicitly specifies `y0 = b + (A' - b) H` and `yt = b + (C' - b) H D + h` (implemented verbatim in `tests/hidden_sim.py`). The solver mis-modeled the relative affine distortion `D` as acting on uncentered coordinates (`yt ≈ y0 @ D + offset`, omitting the frame-varying `b (I - D)` term both in `bundle_recovery.py` and in its own synthetic self-test), which corrupted its block calibration, bridge inversion, and downstream coupled switching/pose/gap recovery across all six hidden regimes.

---

## 2. Absolute Final Gate: 2025–2026 Full-Text Grounding & Day-1 Anonymity
- **Full-Text Paper & Upstream Repo (`authoring/bme-241-iclr-unified-biomolecular-trajecto/`)**:
  - `paper.txt`: present (`89,429` chars `>= 14,000`).
  - `paper.pdf`: present (`8,911,864` bytes, valid `%PDF-1.7` header).
  - `upstream-repo/`: present (`193` entries, `git HEAD = c08e5e3cd49d45c6d748387e78224843bd356f50`).
  - `PROVENANCE.md`: present, records exact 2026 venue (`ICLR 2026`, `arXiv 2602.07588v2`) and explicit Paper Sections/Equations ↔ Upstream Repo Files mapping (`module/interpolant_matcher.py`, `utils/geometry.py`, `module/model.py`, `eval_prot.py`, `module/graph.py`, `module/torchmd_et.py`).
- **Critical-Path Real-Systems Integration**: Byte-locked 4,037-byte upstream `StochasticInterpolantMatcher` prefix (`environment/interpolant_matcher.py`) and verbatim `kabsch_numpy` (`environment/geometry.py`) enforced by SHA-256, AST, and runtime singleton checks in `tests/hidden_eval.py`.
- **Day-1 Anonymity & Zero Provenance Leaks (`tasks/bme-241-iclr-unified-biomolecular-trajecto/`)**: Full regex audit confirmed **0** provenance leaks (title, authors, venue, DOI, URLs, upstream repo/model/dataset names) and **0** identity/infra leaks (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirrors).

---

## 3. Adjudication Decision
Finalized as **`sol62-medium-unsolved-0of1`** (`status = "finalized"`, `score = 96`, `harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `real_systems_verified = true`, `anonymity_clean = true`, `gpu_required = false`).
