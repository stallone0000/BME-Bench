# Role C Independent Audit Report — `bme-252-iclr-care3r-contact-aware-feed-for`

**Verdict**: `ready_for_luna`  
**Audit Score**: `96 / 100`  
**Defects**: `0`  
**Theme / Stack**: `T09_BRB` / `physics-robotics` (`linux/arm64`, CPU-only, Harbor 0.28.0)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Evidence Verified on Disk | Status |
|---|---|---|
| Publication Year | `seed_spec.json` `pub_year = 2026` (arXiv:2612.37408v1, Dec 2026; ICLR 2027 masthead) | PASS |
| `paper.pdf` | Valid PDF 1.7 document (`authoring/.../paper.pdf` -> prefetched 28-page PDF) | PASS |
| `paper.txt` | Exists on disk: **92,880 bytes** (`3,515` lines, `>= 14,000` chars); header matches paper title & authors | PASS |
| `upstream-repo/` | Exists with exact `HEAD = 7cebd5bc2383e1cf85644f40870fd5a2949193e9` matching `seed_spec.json` | PASS |
| `PROVENANCE.md` | Explicitly maps Paper §2, §3.1, §3.2 (Fig 4, Eqs 1–3), §3.2–3.3 (Eqs 4–7), §4, and Appendices A–F to 6 verified upstream files (`care3r/data/esd_contact.py`, `care3r/models/care3r_model.py`, `care3r/models/layers/scale_head.py`, `care3r/data/prepare_esd_contact.py`, `care3r/models/loss.py`, `docs/benchmark-plan.md`) | PASS |
| Critical-Path Upstream Integration | `environment/prepare.py` directly preserves the upstream endoscopic geometric supervision operator (`bilinear`, `unproject`, two-ring masked SVD plane fit, ray-plane intersection, law-of-cosines anchor discriminant, positive root, and inverse-conditioning weighted median from `care3r/data/prepare_esd_contact.py`), protected by byte-for-byte SHA-256 prefix lock (`4,581` bytes), anti-monkey-patch line check (`< line 119`), and dynamic call-count instrumentation (`ctrl2_bypass = 0.0`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Regex scan across entire `tasks/bme-252-iclr-care3r-contact-aware-feed-for/` tree** (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0 matches** for paper title, `CARE3R`, all 11 author names, `ICLR`, `arXiv`/`bioRxiv`, `2612.37408`, `DOI`, `GitHub`/`GitLab`, `http://`/`https://`, or `ESD-Contact`.
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T09_BRB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no `[verifier.environment]`** section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering Computation**: Endoscopic surgical dissection 3D contact-clearance reconstruction from noisy calibrated stereo depth, segmentation masks (`tissue`, `knife`, `other instrument`, `ignored`), tracked tip/shaft/landmarks, and drifting/outage-prone side-camera Euclidean distances + 9.20 mm rigid shaft gauge. Combines masked surface estimation, two-ring SVD plane orientation, ray-sphere two-root disambiguation, exponential tip-bend blade reconstruction under distal depth loss, and coupled multi-sensor temporal smoothing with contact/release kinks. Not a stdin/stdout JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, enforces 2-thread BLAS/OMP/MKL/Torch caps, and copies only `*.py` and `CONTRACT.md`.
  - 100% offline and deterministic (`determinism_max_diff <= 1e-9` verified under swapped clip ordering).
  - Peak memory verified at `75.54 MiB` (`<= 3072 MiB` budget) and total suite runtime `35.873 s` (`<= 600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Anti-Shortcut / No Recipe Leak**: `CONTRACT.md` specifies acquisition intrinsics, schema, physical phantom behavior, measurement geometry, hard invariants, and SLA formulas without leaking closed-form solver recipes (no IRLS weights, Kronecker spatiotemporal blade priors, Cauchy branch-selection cost, or coupled Gauss-Newton kink-relaxation equations). The problem is a noisy multi-sensor inverse-geometry task across 168 hidden clips, not self-fuzzable or self-certifiable.
- **100% Fairness**: Every tested constraint—fixed-prefix SHA-256, zero stdout, read-only input immutability, determinism, per-frame bounds (`b0 in [15, 60]`, `|b1..b5| <= 10`, `z_k in [10, 65]`, `|z_{k+1} - z_k| <= 4`, `projection >= 0.35`, `gap in [-1e-7, 6.0]`, exact contact `<= 1.04 mm`, `clean_gap >= 1.5 -> gap > 0.5 mm`), all 5 pooled ceilings, and all 60 per-regime ceilings—is explicitly stated in `instruction.md` and `environment/CONTRACT.md`. Zero flaky host-load microbenchmarks.
- **Oracle Integrity**: `solution/solve.sh`, `solution/restore.py`, and `solution/fusion.py` contain zero `/tests/` access, zero cheating, and preserve the exact 4,581-byte fixed prefix of `prepare.py` (`sha256 = 293864c8beb87616e8fef9ebb545cbd361d6d62b8401807a963db30815d4b33e`).
- **Discrimination Controls Verified (`authoring/.../b-controls/final-logs-*`)**:
  - `ctrl1_nop`: `reward = 0.0` (`6 / 83` pass)
  - `ctrl2_bypass` (redefines `reconstruct` below marker): `reward = 0.0` (`0 / 2` pass; caught immediately by anti-monkey-patch check)
  - `ctrl3_decoupled_naive`: `reward = 0.0` (`6 / 83` pass)
  - `ctrl4_strong_competent` (Huber quad + SavGol, smoothed gauge, 2-branch 3D Huber gap, constant knife offset, quadratic blade): `reward = 0.0` (`35 / 83` pass; fails `Near`, `Far`, `Shape`, `Motion` across all 12 regimes)
  - `ctrl5_exp_blade_strong` (Huber quad + SavGol, smoothed gauge, 2-branch 3D Cauchy gap, fixed `lam=0.125` exponential blade, median-filtered drifting knife offset, SavGol gap): `reward = 0.0` (`49 / 83` pass; fails `Near=0.1090`, `Far=0.0941`, `Shape=0.0876`, `Motion=0.0681` across all 12 regimes)

---

## 5. Native Harbor 0.28.0 Receipts & Independent Ground-Truth Spot-Checks (PASS)

### Verified Role B Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)

All task files under `tasks/bme-252-iclr-care3r-contact-aware-feed-for/` have modification timestamps strictly earlier than both Harbor jobs (`<= 14:18:00` vs Harbor finish times `14:18:55` and `14:19:54`):

- **Oracle (`bme-252-iclr-care3r-contact-aware-feed-for-oracle`)**:
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null` (`n_errored_trials = 0`)
  - `verifier/results.json`: `83 / 83` passed, `fatal_error = null`, `elapsed_sec = 35.873`, `peak_rss_mib = 75.54`
  - Pooled metrics vs ceilings: `near = 0.05683 (<= 0.079, 28.07% headroom)`, `far = 0.05916 (<= 0.071, 16.68% headroom)`, `shape = 0.03907 (<= 0.048, 18.60% headroom)`, `normal = 0.51440 (<= 0.650, 20.86% headroom)`, `motion = 0.04716 (<= 0.061, 22.69% headroom)`
  - Minimum headroom across all 65 continuous SLAs (5 pooled + 60 per-regime): **16.68%** (`pooled.far`, well above `>= 15%` requirement).
- **Nop (`bme-252-iclr-care3r-contact-aware-feed-for-nop`)**:
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null` (`n_errored_trials = 0`)
  - `verifier/results.json`: `6 / 83` passed, `fatal_error = null`, `elapsed_sec = 28.245`, `peak_rss_mib = 48.10`.

### Independent Ground-Truth & Contract Spot-Checks (Executed inside `bmebench-base-physics-robotics:arm64`)

1. **Plane Geometry Equivalence (`prepare.distance_targets` vs `phantom_gen.eval_frame_plane`)**: Across 5 regimes (`R01`, `R02`, `R03`, `R10`, `R12`, 320 frames), maximum discrepancy is `normal: 7.22e-16`, `intercept: 7.11e-15 mm`, `projection: 6.66e-16` — exact machine-epsilon match.
2. **Exhaustive 168-Clip Contract Invariant Audit**: Every one of the `12 × 14 = 168` generated hidden clips satisfies float32 `depth in [0, 80]`, uint8 `mask subset {0, 1, 2, 10}`, `ranges in [0, 20]`, read-only flags, zero NaNs, presence of exact `0.0` contacts and `>= 1.5 mm` hover, valid gauge/ranges/blade observations, and all ring & anchor coordinates strictly inside `[0, 95] × [0, 79]`.
3. **Exact Ground-Truth Scoring Sanity**: Submitting `(b_clean, z_stations_clean)` on `R12` clip 0 yields `0` violations and machine-zero errors (`near = 9.80e-16`, `far = 1.67e-15`, `shape = 0.0`, `normal = 6.08e-07 deg` from `arccos(1 - eps)`, `motion = 2.08e-15`).
4. **Ceiling & Dimension Consistency**: `evaluate.py` constants (`POOLED_CEILINGS`, `REGIME_CEILINGS`, `12` regimes × `14` clips) match `CONTRACT.md` verbatim.

---

## 6. Final Decision

All mandatory iron-law, real-BME-systems authenticity, anonymity, fairness, discrimination, and Harbor 0.28.0 receipt checks pass with **0 defects** and **score 96 / 100**. Approved as **`ready_for_luna`**.
