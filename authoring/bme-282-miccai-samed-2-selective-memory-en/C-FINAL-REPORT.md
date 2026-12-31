# Role C Final Gate Adjudication Report — `bme-282-miccai-samed-2-selective-memory-en`

- **Status:** `finalized`
- **Difficulty Label:** `sol62-medium-unsolved-0of1`
- **Gate Mode / Round:** `sol62_medium_x1` / Round `0`
- **Score:** `95 / 100`
- **Subdomain / Stack / GPU:** `T03_MIC` / `imaging-gpu` / `gpu_required: false` (`gpus = 0`, deterministic CPU PyTorch)
- **Verified UTC:** `2026-12-31T10:18:36Z`
- **Task Checksum (consistent across Oracle, NOP, and `gpt-6.2-sol`):** `d425658fc5052dffb795be8a597d893b9a5a0f448b60f36e0bface96331f4ded`

---

## 1. Native Harbor 0.28.0 Execution & Difficulty Gate Adjudication

| Run | Trial Directory | Reward | Pass / Total | Exception | Elapsed |
|---|---|---:|---:|---|---:|
| `oracle` | `bme-pf-bme-282-miccai-samed-2-selecti-ora-r0/bme-282-miccai-samed-2-selective__SiuKCgw` | **1.0** | `89 / 89` (`F0`–`F7` 8/8) | `null` | `83.41 s` |
| `nop` | `bme-pf-bme-282-miccai-samed-2-selecti-nop-r0/bme-282-miccai-samed-2-selective__QvamqTu` | **0.0** | `3 / 89` | `null` | `34.39 s` |
| `gpt-6.2-sol` (`medium`, a1) | `bme-sol-bme-282-miccai-samed-2-s-r0-a1-1798711716/bme-282-miccai-samed-2-selective__zcAUHyF` | **0.0** | `65 / 89` | `null` | `439.28 s` (verifier `82.76 s`) |

### Solver Trace & Fairness Verification (`gpt-6.2-sol medium`)
- **Zero Infra/Harness Errors:** `result.json` confirms `exception_info: null`, `reward_valid: true`, `rate_limited: false`, and `agent/codex.txt` (`73` JSONL events) has `0` error events.
- **Genuine Real-Systems Engineering:** The solver executed `13` completed shell commands (`37` turns, `11,900` output tokens, `3,954` reasoning tokens), read `CONTRACT.md` and all engine files (`adapter.py`, `bank.py`, `stream.py`, `smoke.py`), wrote a phase-aware memory policy and subpixel step-profile contour decoder, built a multi-level synthetic cine benchmark to iterate on regularization and profile fitting, and verified `python3 smoke.py` plus deterministic geometry replay.
- **Zero Structural/Contract Traps:** The solver passed **100%** of `F0_integration_and_anti_bypass` (`3/3`, calling `temporal_forward=33`, `select_mem=32`, `update_mem=33`), `F1_purity_determinism_and_causality` (`4/4`, `max_abs_diff=0.0`, `563.5 MiB` RSS), `F2_edge_cases_and_hard_geometry` (`5/5`), hard geometry across all `120` studies × `33` frames, `cavity_area` across all `12` regimes (`0.006263 <= 0.008000`, headroom `+21.7%`), and `R07_spatial_gain_unclipped` (`6/6`).
- **Genuine Biomedical Algorithmic Failure Mode:** Failure (`24/89` checks) stems strictly from cardiac cine MR modeling difficulty:
  - Pooled SLAs (`F7`, `1/5`): `wall_dice` `0.030013 > 0.022850` (`-31.3%`), `tail_mm` `0.779633 > 0.510000` (`-52.9%`), `wall_area` `0.027989 > 0.019900` (`-40.6%`), `motion_mm` `0.202350 > 0.127000` (`-59.3%`); contrast with oracle's `+16.4%` to `+29.8%` pooled headroom.
  - Per-regime failures concentrated in `motion_mm` (`11/12` regimes), regional wall motion (`R03`), heavy Rician noise + PSF blur (`R08`), phase-encoding motion ghosts (`R09`), and compound stress (`R11`: `wall_dice -39.6%`, `tail_mm -64.5%`, `wall_area -69.7%`, `motion_mm -63.8%`).
- **Fairness Verdict:** No task bug, verifier flaw, or hidden trap. Valid `0/1` failure (`sol62-medium-unsolved-0of1`).

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity Audit

| Check | Verification Result | Status |
|---|---|---|
| `paper.txt` (`>= 14,000` chars) | Exists (resolves to prefetched full text), `25,983` chars | **PASS** |
| `paper.pdf` | Exists (`%PDF-1.5`, `6,709,762` bytes, 11 pp) | **PASS** |
| `upstream-repo/` | Exists, `git rev-parse HEAD` == `6938fa39cee9a43b43da9d771b00388209f558cf` (matches `seed_spec.json` & `PROVENANCE.md`) | **PASS** |
| `PROVENANCE.md` | Exists (`3,182` bytes), exact `MICCAI 2025` venue + §3.1/§3.2/§3.3/§4.1–4.5 ↔ upstream repo file mapping | **PASS** |
| Zero provenance leaks in `tasks/bme-282-.../` | Full regex scan: `0` leaks (no paper title, authors, venue, DOI, arXiv ID, repo name/URL, or `sam2`/`hieradet` names) | **PASS** |
| Zero anonymity/host/mirror leaks in `tasks/bme-282-.../` | Full regex scan: `0` leaks (no usernames, `spark-7873`, `labdata`, `/data/shared`, or mirror URLs; only `http://www.apache.org/licenses/` inside verbatim Apache 2.0 `environment/LICENSE`) | **PASS** |
| Cleanliness (`tasks/bme-282-.../`) | `0` symlinks, `0` dotfiles; `task.toml` clean (`gpus = 0`, no `[verifier.environment]`) | **PASS** |

---

## 3. Final Decision

Task `bme-282-miccai-samed-2-selective-memory-en` passes all Role C final adjudication gates and is finalized as **`sol62-medium-unsolved-0of1`** (`score = 95`).
