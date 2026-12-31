# Role C Final Gate Adjudication Report — `bme-275-aaai-rhythmmamba-fast-lightweight`

- **Task ID**: `bme-275-aaai-rhythmmamba-fast-lightweight` (`T01_BSP`, stack `neuro-signal`)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode = sol62_medium_x1`, `round = 0`)
- **Score**: **96 / 100**
- **Verified UTC**: `2026-12-31T08:33:33Z`
- **GPU Required**: `false` (CPU-only, `gpus = 0`)

---

## 1. Harbor 0.28.0 Difficulty Gate Adjudication (`gpt-6.2-sol medium`, Round 0)

- **Trial directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-275-aaai-rhythmmamba-r0-a1-1798705466/bme-275-aaai-rhythmmamba-fast-li__BSjWekk`
- **Execution validity**: **VALID**
  - `result.json`: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`.
  - Identical `task_checksum = ee317fef43ff76ac87e3e5ef3027f5b526dcf5872f4cecf2d71c8d0620faaa1f` across `oracle` (`1.0`), `nop` (`0.0`), and `sol62_medium` (`0.0`) receipts.
  - `agent/codex.txt`: The solver ran 20 real commands over 25 turns (`483.38 s` total, `4,933` reasoning output tokens), read `CONTRACT.md`, `stem.py`, `predictor.py`, and `smoke.py`, implemented full offline CPU extensions (`stem.py` 11.4 KB, `predictor.py` 9.3 KB), passed `smoke.py` plus its own synthetic checks, and cleaned up `__pycache__`.
- **Verifier outcome (`verifier/results.json`)**: `21 / 22` checks passed (`elapsed_sec = 166.936 s`, `total_rss_mib = 258.82 MiB`), including all 6 integration/integrity checks, both boundary probes (`47 bpm` and `148 bpm`), 11/12 hidden regimes, and pooled 12-regime averages.
- **Root cause of genuine failure (`regime_low_snr_dark_skin_weak_pulse`)**:
  - Exceeded 3 of 5 regime SLAs:
    - `waveform = 0.348071 > 0.328` (oracle: `0.24421`, 25.5% headroom)
    - `slope = 0.602642 > 0.421` (oracle: `0.32126`, 23.7% headroom)
    - `rate_change = 4.147772 > 4.040` (oracle: `1.81588`, 55.1% headroom)
  - **Biomedical / signal-processing diagnosis (no task or grader bug)**:
    - In `low_snr_dark_skin_weak_pulse` (`tests/simulator.py:451-458`), darker skin reflectance (`g_skin in [0.10, 0.22]`, well inside `[0.035, 0.99]`) combined with realistic signal-dependent sensor noise increases log-domain noise (`sigma / I`) by ~3–4× while green pulsatile optical depth is weaker (`alpha_G in [0.0019, 0.0029]`, matching `CONTRACT.md`'s "a few thousandths"). All physics strictly match `CONTRACT.md`.
    - The solver performed unconstrained per-tile 13-knot time-varying strip/motion regressions without errors-in-variables correction for reference-strip sensor noise (despite `CONTRACT.md` noting reference sensor noise), applied unregularized exact spectral/recursive inverse filtering in `_undo_block`, and fit lightly regularized (`+= 0.002`) local 3-harmonic envelopes with high-frequency inverse-gain boosting (`sosfreqz`), amplifying high-frequency log-sensor noise into the 2nd/3rd harmonics (`slope = 0.603`) and instantaneous frequency derivative (`rate_change = 4.148`). Notably, the solver even observed high slope error (`0.475`) in its own weak-pulse mock (`mode 4`) and noted it in its final message without re-verifying after its last edit.
  - **Fairness confirmed**: Oracle passes `22 / 22` (`reward = 1.0`, `34.07 s`, `247.5 MiB RSS`) with `>= 17.7%` headroom on every single SLA (and `23.7%–55.1%` headroom on the failing metrics in `low_snr_dark_skin_weak_pulse`).

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity

- **2025 Full-Text Paper**:
  - `authoring/.../paper.txt`: **50,634 bytes** (`>= 14,000` chars).
  - `authoring/.../paper.pdf`: **1,170,805 bytes** (valid `%PDF-1.5`).
- **Official Upstream Repo**:
  - `authoring/.../upstream-repo/`: verified `HEAD = 1533ad21cb4ae0d31e9dbb9afb0b1eefbed54aed`.
- **Provenance Mapping**:
  - `authoring/.../PROVENANCE.md`: records exact venue (**AAAI 2025**, arXiv:2404.06483v2) and maps Sections §3.1–§3.4, Appendix A–C, and Equations (1–10) to official upstream files (`RhythmMamba.py`, `mamba_simple.py`, `selective_scan_interface.py`, `RhythmMambaTrainer.py`, `TorchLossComputer.py`, `post_process.py`).
- **Day-1 Anonymity & Zero Provenance Leaks**:
  - Full-tree scan across `tasks/bme-275-aaai-rhythmmamba-fast-lightweight/` for paper title, author names, venue, arXiv/DOI/URLs, dataset names (`PURE`, `UBFC`, `VIPL`, `MMPD`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), host/group/path leaks (`spark-7873`, `labdata`, `/data/shared`), and domestic mirrors returned **0 matches (`CLEAN_ZERO_MATCHES`)**.

---

## 3. Final Decision

Finalize **`bme-275-aaai-rhythmmamba-fast-lightweight`** as **`sol62-medium-unsolved-0of1`** with `score = 96`, `real_systems_verified = true`, `anonymity_clean = true`, and `gpu_required = false`.
