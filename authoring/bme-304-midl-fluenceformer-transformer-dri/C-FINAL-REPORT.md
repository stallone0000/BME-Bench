# Role C Final Gate Adjudication Report — `bme-304-midl-fluenceformer-transformer-dri`

**Final Status**: `finalized`  
**Difficulty Label**: `sol62-medium-unsolved-0of1`  
**Gate Mode**: `sol62_medium_x1` (`openai/gpt-6.2-sol`, `medium` reasoning effort, Round 0)  
**Score**: `95 / 100`  
**Subdomain / Stack**: `T10_TDST` / `physics-robotics` (`gpu_required = false`)

---

## 1. Harbor `gpt-6.2-sol medium` Difficulty Gate Verification — VALID FAILURE (`0/1`)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-304-midl-fluenceform-r0-a1-1798716994/bme-304-midl-fluenceformer-trans__ADQvFjc`
- **Execution Integrity**:
  - `result.json`: `reward = 0.0`, `reward_valid = true`, `exception_info = null`.
  - `task_checksum = fc20b332dd59fc6ea9559c8fa378c9ff1eb809f0894204c8c58130c9c7d3941f`, identical to verified native Harbor 0.28.0 `oracle` (`bme-pf-bme-304-midl-fluenceformer-tra-ora-r0`, reward `1.0`, `160/160`) and `nop` (`bme-pf-bme-304-midl-fluenceformer-tra-nop-r0`, reward `0.0`, `7/160`) receipts; zero post-run edits to `tasks/bme-304-midl-fluenceformer-transformer-dri/`.
  - `trial.log` and `agent/codex.txt`: Zero Harbor, Docker, or proxy errors. The solver executed 55 turns / 36 shell commands (`597.38 s` total elapsed, `7,167` reasoning tokens), authored a full 17.2 KB joint association, planar log-gain calibration, and preconditioned CG MAP solver in `/workspace/predict_save.py`, validated it on a self-built local synthetic benchmark and `python3 smoke.py`, and exited cleanly.
  - Verifier ran cleanly in `90.186 s` (peak worker RSS `652.99 MiB <= 3 GiB`, reversed-order stateless repeatability `max_abs_diff = 0.0`).
- **Root Cause of Failure (Genuine Radiotherapy Inverse-Problem Complexity)**:
  - Passed `157 / 160` checks (all integrity, contract, repeatability, memory, 11/12 quantitative locks, and 142/144 per-case dose-volume safety checks).
  - Failed strictly on target dose distribution fidelity and clinical `D95` coverage:
    - `regime_lock_tdist`: `0.004012` in `R12_combined_stress` vs ceiling `0.00375` (oracle: `0.002230`, `40.5%` headroom).
    - `R01_standard_pelvis_c10`: `d95_err = 0.023642 > 0.021` safety ceiling.
    - `R12_combined_stress_c10`: `d95_err = 0.028537 > 0.021` safety ceiling (oracle max safety across all 144 cases: `0.011779`, `43.9%` headroom).
  - **Technical Diagnosis**: The solver parameterized `X = aperture * modulation` with heavy uniform biharmonic/Laplacian smoothing (`85 * curvature + 12 * gradient`) pulling toward uniform modulation and applied a high-pass spatial contrast filter (`_dose_filter`, `(I + 0.105 L)^2`) to observed dose residuals. While this achieved strong smooth field/gradient/energy scores (`field=0.04436`, `grad=0.11484`, `energy=0.01057`), it over-smoothed modulation across the PTV boundary/penumbra and distorted low-frequency target dose delivery, inflating `tdist` and `D95` quantile error. By contrast, the oracle uses direct aperture-weighted curvature regularization with dose-only warm-start and Schur-complement gain marginalization under unfiltered IRLS dose fidelity, clearing every continuous SLA with `16.8%–43.9%` headroom.
  - **Fairness Conclusion**: Zero task bugs, zero grader bugs, and zero hidden traps.

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity Audit — PASS

- **2025–2026 Full-Text Paper**:
  - `authoring/bme-304-midl-fluenceformer-transformer-dri/paper.pdf`: Verified (PDF 1.7, 16 pages, `2,294,942` bytes) — *FluenceFormer: Transformer-Driven Multi-Beam Fluence Map Regression for Radiotherapy Planning*, MIDL 2026 / arXiv `2512.22425v2` (5 March 2026).
  - `authoring/bme-304-midl-fluenceformer-transformer-dri/paper.txt`: Verified (`44,024` chars `>= 14,000` chars).
- **Official Upstream Repository**:
  - `authoring/bme-304-midl-fluenceformer-transformer-dri/upstream-repo/`: Verified at exact `HEAD` commit `804ec7799cca82d5341d2c8045943b27b62ce4a1`.
  - Substantive critical-path integration confirmed (`network.py`, `losses.py`, `predict.py`, `field.f32` all match `tests/frozen_hashes.json` SHA-256 locks and execute on every hidden case).
- **Provenance Mapping**:
  - `authoring/bme-304-midl-fluenceformer-transformer-dri/PROVENANCE.md`: Verified with exact MIDL 2026 venue, repository SHA, and section/equation/table ↔ upstream file mapping.
- **Zero Provenance & Anonymity Leaks**:
  - Exhaustive case-insensitive scan across `tasks/bme-304-midl-fluenceformer-transformer-dri/` confirmed **zero** leaks of paper title, authors, affiliations, venue, DOI, arXiv ID, repo URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), `labdata`, `/data/shared`, or domestic mirror URLs.

---

## 3. Summary Table

| Check | Result | Evidence |
|---|---|---|
| Harbor `oracle` | `1.0` (`160/160`, `92.2 s`) | `bme-pf-bme-304-midl-fluenceformer-tra-ora-r0` |
| Harbor `nop` | `0.0` (`7/160`, `41.4 s`) | `bme-pf-bme-304-midl-fluenceformer-tra-nop-r0` |
| Harbor `gpt-6.2-sol medium` | `0.0` (`157/160`, `90.2 s` verify) | `bme-sol-bme-304-midl-fluenceform-r0-a1-1798716994` |
| Full-Text Paper + Official Repo | PASS | `paper.pdf` (16 pp), `paper.txt` (`44,024` B), `HEAD 804ec779...` |
| Anonymity & Provenance Clean | PASS | `0` matches across `tasks/bme-304-midl-fluenceformer-transformer-dri/` |
| Final Decision | **`finalized`** | `sol62-medium-unsolved-0of1` (Score `95`) |
