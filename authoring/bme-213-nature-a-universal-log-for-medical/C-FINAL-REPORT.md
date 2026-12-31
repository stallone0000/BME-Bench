# Role C Final Gate Adjudication — `bme-213-nature-a-universal-log-for-medical`

**Finalized · `sol62-medium-unsolved-0of1` · round 0 · `2026-12-31T06:50:34Z`**

- **Task**: `bme-213-nature-a-universal-log-for-medical` (`T11_BHI`, `neuro-signal`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Decision**: `finalized` (`sol62-medium-unsolved-0of1`) — no Role A or Role B repair warranted
- **Quality Score**: `95 / 100` (retaining prior Role C audit score; `-5` for non-blocking post-write `KeyError: 'total'` logging quirk on `WorkerError` path)
- **Task Checksum (identical across oracle, nop, and sol62 trials)**: `b1136e7571f691d1524df62b6e9b6a879b31b3ec69cdb20941d21394ebb47487`

---

## 1. Native Harbor 0.28.0 Difficulty Gate (`gpt-6.2-sol medium`, Round 0)

Inspected `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-213-nature-a-univers-r0-a1-1798698377/bme-213-nature-a-universal-log-f__StfNs23`:

- **Valid Execution**: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`, total trial wall time `1347.16s` (`agent_execution`: `836.1s`, `verifier`: `483.4s`). Zero Harbor, Docker, proxy, or API errors in `trial.log`, `result.json`, or `agent/codex.txt`.
- **Genuine Solver Effort**: `agent/codex.txt` shows `126` completed items (`50` completed shell commands / `100` command start+completion events, `3,554,636` input tokens, `32,255` output tokens, `10,440` reasoning output tokens). The solver read `CONTRACT.md` and all starter modules, built local synthetic PPG + motion-artifact benchmarks, implemented `link` and `PPGRecording.recover` in `waveforms.py` and `detect` in `beat_overlay.py`, verified `smoke.py` and byte-identical replay, and left its edits in `/workspace`.
- **Genuine Biomedical Signal-Processing / Algorithmic Efficiency Failure**:
  - In `verifier/results.json`, the solver passed `54/55` executed checks — integrity (`3/3`), admission-0 linkage & validity torture (`2/2`), and the first 7 scored regimes (`r00_balanced_clinical` through `r06_overlapping_dropouts`, `49/49` with `16.84%–52.69%` headroom) — before hitting the main-worker timeout at `480.002s` during `r07` (`worker timeout waiting for 24808 bytes (got 0); stderr=`, peak combined RSS `289.14 MiB`).
  - Root cause verified in `agent/codex.txt`: although the solver added `ThreadpoolController().limit(limits=1, user_api="blas")` (`item_111`), its final estimator (`item_114`–`item_124`) used a fine-grained B-spline basis (`_gain_basis(..., 90)`), ran 4 iterative joint refits over coupled motion and harmonic bases with dense QR nuisance projections, and doubled row counts with curvature augmentation (`emphasis = 1.2`) on iteration 3 without re-profiling runtime after those edits. Its per-window latency (`~0.28–0.31s/window`, projecting to `~610–675s` over `2,184` windows) violated the explicitly contracted `480s` main-worker budget.
  - **Contract Fairness Confirmed**: `environment/CONTRACT.md` explicitly states the `2` CPU core budget, `600s` total / `480s` main-worker / `120s` fresh-worker limits, `2,160` scored windows (`10` regimes × `9` admissions × `24` recordings) + `1` validity admission (`24` windows), and that any timeout yields `0.0`.
  - **Reference Comparison (same task checksum)**:
    - **Oracle** (`bme-213-nature-a-universal-log-f__fZvZFXr`): `reward = 1.0` (`87/87` PASS, `exception_info = null`) in `56.482s` total (`main_worker = 53.987s`, `fresh_worker = 2.062s`, peak RSS `284.78 MiB`) — **8.9× faster** than the `480s` main-worker limit via compact degree-5 Legendre bases, curvature pre-whitening, and `O(N)` 7-harmonic complex demodulation.
    - **Nop** (`bme-213-nature-a-universal-log-f__aQ4t7iZ`): `reward = 0.0` (`3/4` PASS, `exception_info = null`).
  - **Non-blocking Verifier Logging Note**: On `WorkerError`, `tests/grade.py:1102` replaces `timing_sec` without `'total'`, causing a post-write `KeyError: 'total'` in `test-stdout.txt` *after* `verifier/results.json` and `verifier/reward.txt` (`0.0`) are written cleanly and `test.sh` exits `0`. Does not affect correctness, fairness, or Harbor reward validity.

---

## 2. Full-Text 2025–2026 Paper, Official Repo & Day-1 Anonymity Gate

- **Full-Text Paper & Upstream Repo**:
  - `authoring/bme-213-nature-a-universal-log-for-medical/paper.txt`: exists, `176,778` chars (`177,581` bytes, `>= 14,000`).
  - `authoring/bme-213-nature-a-universal-log-for-medical/paper.pdf`: exists, `35,855,740` bytes (`61` pages).
  - `authoring/bme-213-nature-a-universal-log-for-medical/upstream-repo/`: exists, verified clean git checkout at exact `HEAD = afc13a078da5ed439955b6862399c12306e9566d` (`mims-harvard/medlog`).
  - `authoring/bme-213-nature-a-universal-log-for-medical/PROVENANCE.md`: exists (`5,368` bytes), accurately maps Nature (2026, DOI `10.1038/s41586-026-11510-7`) sections and Methods §2 lines directly to `src/vietnam/{prepare.py,waveforms.py,beat_overlay.py}` retained on the critical execution and grading path (`waveforms.bandpass`, `audit.strata`, `Archive.{window_median_beat,medoid_window,middle_beat}`).
- **Anonymity & Provenance Leak Scan (`tasks/bme-213-nature-a-universal-log-for-medical/**`)**:
  - **Zero** local identity/infrastructure/mirror leaks (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirror URLs).
  - **Zero** paper titles, author names, venues, DOIs, URLs, or clinical-site identifiers across all agent-visible files (`instruction.md`, `task.toml`, `environment/**`), `tests/**`, and `solution/**`.
  - Package-root `NOTICE` contains only standard MIT license boilerplate (`Copyright (c) 2025 Zitnik Lab`), sits outside the Docker build context (`environment/Dockerfile` copies only `environment/` into `/workspace`), and is never visible to the agent.
