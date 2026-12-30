# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-180-naturemachin-cardiac-health-assess` (Round 1)

**Verdict**: **`needs_b_repair`** (Score: **58 / 100**)

Role A's Round 1 task formulation, paper/repo grounding, anonymity, real-BME-systems authenticity, and contract fairness are **clean (0 Role A defects)**. However, **Role B's Round 1 verification is incomplete and inconsistent**: the on-disk native Harbor 0.28.0 `oracle` receipt still has **`reward.txt = 0.0` (69/80 pass, 11 ST failures)** from before Role B's 16:11 edit to `tests/generator.py`, `B-REPORT.md` and `B-STATUS.json` were never updated from Round 0 (timestamp 11:58), Round 0's winning strategy (`r0_winner`) was never verified to fail `0.0` on Role B's Round 1 tests, one per-regime metric (`sla:I + II:T`) sits at `12.30%` headroom (`< 15%`), and a residual Role B Docker image remains on disk.

---

## 1. Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Result | Evidence |
|---|---|---|
| Publication year | **PASS** | `pub_year = 2026` (Nature Machine Intelligence 8(2), 220–233, DOI `10.1038/s42256-026-01180-5`; 2025 arXiv `2507.01045`) in `seed_spec.json` |
| `paper.txt` (`>= 14,000` chars) | **PASS** | `61,199` bytes on disk (symlink to prefetched full text) |
| `paper.pdf` (valid PDF) | **PASS** | `3,898,852` bytes, valid `%PDF-1.7` header, 15 pages |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` = `a699d8909541a4ac1a629bebd5e13148df70b60b` (exact match to `seed_spec.json`) |
| `PROVENANCE.md` mapping | **PASS** | Maps paper sections/figures/tables (Figs 1–4, 6–8; Tables 1–3) to exact upstream repo lines (`network/model.py`, `utils/preprocess.py`, `utils/extract_*_feature.py`) and explicitly separates upstream code from Round 0/1 benchmark extensions |
| Critical-path source integration | **PASS** | `environment/network/backbone.py` preserves upstream `FeedForward`, `Attention` (pair-masked self-attention), `Transformer`, and `Encoder` signal path; `environment/network/model.py` preserves `ChannelWiseLinear` verbatim (LF-normalized); frozen `receiver.npy` (`56,149` flat `<f4` weights) is exercised on every beat and enforced by `zero_tokens` & `zero_readout` interventions (`standalone-bypass` fails `0.0`) |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Regex scan across `tasks/bme-180-naturemachin-cardiac-health-assess/`**: **0 matches** for paper title, authors (`Xiao Gu`, `guxiao`), venue (`Nature Machine Intelligence`), DOI (`10.1038`), arXiv/bioRxiv IDs (`2507.01045`), GitHub/GitLab URLs, model acronym (`CSFM`), dataset names (`CODE-Full`, `1.7 million`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Binary payload audit (`network/receiver.npy`)**: Pure NumPy v1.0 header `{'descr': '<f4', 'fortran_order': False, 'shape': (56149,)}` (`224,596` payload bytes), zero pickled objects or embedded metadata.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 1200.0`, `agent.timeout_sec = 3600.0`.
- **Public SHA-256 integrity**: All 9 public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, `environment/network/{__init__.py,backbone.py,model.py,receiver.npy}`) match `PUBLIC-HANDOFF.md` byte-for-byte.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Domain authenticity**: Genuine 250 Hz multimodal wearable ECG + optical PPG patch-transformer receiver and beat-causal 12-lead inverse ECG reconstruction grounded in 3D cardiac dipole lead fields, exact Einthoven & Goldberger limb-potential conservation (`III = II - I`, `aVR = -(I+II)/2`, `aVL = I - II/2`, `aVF = II - I/2`), physiological effort-lagged repolarization hysteresis (`h_n = 0.8 h_{n-1} + 0.2 e_n`), piecewise beat-clock warping (`D, S, Q, P`), strap reorientation / shared gain jumps, and two-beat total electrical outages requiring PPG-guided state continuity.
- **Container & runtime compliance**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OMP/MKL env vars, runs 100% offline deterministically, and stays well within the `<= 3 GiB` RAM budget (`1195.6 MiB` combined parent + worker peak RSS on oracle).
- **Oracle honesty**: `solution/solve.sh` + `solution/estimator.py` preserves the immutable 35-line prefix of `network/model.py`, never reads `/tests/`, uses only `(wearable, ids, lost, calibration)`, and runs cleanly in ~`69.6 s` (`16.8×` faster than the `1170 s` internal budget).

---

## 4. Contract Fairness & Ground-Truth Spot-Check (PASS with 1 Role B Headroom Note)

Spot-checked `tests/generator.py`, `tests/verify.py`, and `tests/worker.py` line-by-line against `environment/CONTRACT.md`:
1. **Piecewise clock & Catmull-Rom interpolation (`generator.py:181-220, 366-378`)**: Catmull-Rom cubic formula, effort linear interpolation on `-1 + k/4` (`k in [0, 9)`), knot table `[0, 36, 50-20S, 90+20S, 126+Q, 199+Q] -> [0, 36, 50, 90, 126, 199]`, repolarization blend `b = clip((v-90)/12, 0, 1)`, and `h_n = 0.8 h_{n-1} + 0.2 e_n` match `CONTRACT.md` 1:1.
2. **Wearable mixing & artifacts (`generator.py:379-410`)**: Ascending-ID two-axis rotation `G * diag(1+delta1, 1+delta2) * R(theta) * [Y1, Y2]^T`, shared front-end gain on optical channel `G * (1 + opt_bias + N(0, 0.01))`, all contact/activity table values, 4 disjoint two-beat electrical outages, retained QRS patches `2,3` outside bursts, retained PPG patches `3..6`, and pre-encode packet zeroing match `CONTRACT.md` 1:1.
3. **Metric formulas, physics & all 66 ceilings (`verify.py:55-68, 224-247`)**: `Wave`, `Slope` (`diff[:, 41:106] - diff[:, 40:105]`), `Excursion` (`[40, 106)`), `ST` (`[102, 116) - [4, 14)`), `T` (`[116, 188) - [4, 14)`), `Outage` (8 electrically silent beats), limb tolerance `<= 1e-5 mV`, amplitude `<= 4.0 mV`, and all 66 float64 SLA ceilings match `CONTRACT.md` 1:1.
4. **Causal isolation (`worker.py` + `verify.py`)**: Isolated `python3 -I /tests/worker.py` enforces beat-by-beat zero-lookahead streaming over binary stdio, input immutability, stdout cleanliness, fresh-instance exact 4-beat prefix replay, and `zero_tokens` / `zero_readout` interventions.
5. **Headroom note on `tests/generator.py` (16:11 edit)**: In `b-controls/r1/out_oracle/results.json`, 65 of 66 SLA metrics have `15.13%–32.41%` headroom (all 6 pooled metrics `17.17%–26.53%`), **except `sla:I + II:T` at `4.0256 µV` vs `4.59 µV` (`12.30% < 15%`)**.

---

## 5. Role B Receipts & Discrimination Audit (FAIL — Blocking Defects)

| Check | Status | Findings |
|---|---|---|
| Native Harbor 0.28.0 `oracle` receipt | **FAIL** | `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-180-naturemachin-cardiac-health-assess-oracle/bme-180-naturemachin-cardiac-hea__kdrrbah/verifier/reward.txt` is **`0.0`** (`69 / 80` pass, **11 ST checks failed**, e.g. Pooled ST `8.277 µV` vs `6.54 µV`). Job timestamp is `14:48–14:50`, predating Role B's `16:11` edit to `tests/generator.py`. Role B never re-ran Harbor after fixing `generator.py`. |
| Native Harbor 0.28.0 `nop` receipt | **STALE** | `reward.txt = 0.0` (`4 / 5` pass, `exception_info: null`), but run at `14:50` before the `16:11` edit to `tests/generator.py`; must be re-run alongside `oracle` on the final frozen `tests/`. |
| `B-REPORT.md` & `B-STATUS.json` | **FAIL** | Both files are still from **Round 0** (Dec 30 `11:58`): they report Round 0's `95 / 95` checks, `12 regimes × 24 × 48` beats, `timeout_sec = 600.0`, `oracle_verify_sec = 15.855`, and Round 0 controls instead of Round 1's `80`-check streaming verifier. |
| Round 1 `r0_winner` control check | **FAIL** | On Round >= 1, Role B must verify that the previous round's winning strategy (`a-controls/r0_winner/`) fails `0.0` on Role B's hidden tests. `b-controls/r1/` has no `r0_winner` run at all. (Other R1 controls in `b-controls/r1/` do fail `0.0`: `ctrl2_bypass` 12/80, `ctrl3_decoupled_static` 12/80, `ctrl4_strong_competent` 61/80 failing 19 checks across all 10 marginal groups + pooled, `a_strong_competent` 68/80 failing 12 checks across 9 marginal groups + pooled.) |
| `>= 15%` fair oracle headroom across all SLAs | **FAIL** | `b-controls/r1/out_oracle/results.json` shows `sla:I + II:T` at `12.30%` headroom (`4.0256` vs `4.59 µV`), below the `>= 15%` floor. |
| Docker hygiene & timeout hardening | **MINOR** | Residual image `bmebench-b-bme-180-naturemachin-cardiac-health-assess:verify` (`075b3f62c4b3`) was not cleaned up. Also recommend wrapping `python3 -I /tests/verify.py` in `timeout -k 10 1170` inside `tests/test.sh` so a hung candidate beat cannot block until Harbor's outer `1200 s` kill. |

---

## 6. Required Role B Repair Actions

1. **Resolve `sla:I + II:T` headroom (`12.30% -> >= 15%`)** in `tests/generator.py` (while staying 100% faithful to `CONTRACT.md` and ensuring all non-oracle baselines continue to fail `0.0`).
2. **Harden `tests/test.sh`** with `timeout -k 10 1170` around `python3 -I /tests/verify.py`.
3. **Run the complete Round 1 discrimination matrix** against the final frozen `tests/`, explicitly including **`r0_winner`** (`a-controls/r0_winner/`), `nop`, `standalone-bypass`, `decoupled-static`, and at least one genuinely competent baseline (`ctrl4_strong_competent` / `a_strong_competent`), confirming every non-oracle control scores `0.0`.
4. **Re-run native Harbor 0.28.0 `oracle` and `nop`** into `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-180-naturemachin-cardiac-health-assess-{oracle,nop}` against the final frozen `tests/`, confirming fresh `oracle` `reward.txt = 1.0` (`80/80`, `exception_info: null`) and `nop` `reward.txt = 0.0` (`exception_info: null`).
5. **Update `B-REPORT.md` and `B-STATUS.json`** for Round 1 (accurate counts `80`, Round 1 regimes/metrics/headrooms, `r0_winner = 0.0`, and fresh Harbor receipts) and remove any residual `bmebench-b-bme-180-naturemachin-cardiac-health-assess:*` Docker images.
