# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-180-naturemachin-cardiac-health-assess` (Round 1 Re-Audit)

**Verdict**: **`ready_for_luna`** (Score: **95 / 100**)

All prior Role B repair items have been independently verified on disk and resolved with zero remaining defects. Role A's Round 1 formulation, 2026 NMI / 2025 arXiv full-text paper + official repo grounding, Day-1 anonymity, real-BME-systems authenticity, and `CONTRACT.md` fairness are spotless, and Role B's final frozen Round 1 hidden verifier (`tests/`) passes fresh native Harbor 0.28.0 `oracle = 1.0` (`80/80`, `16.07%–34.32%` headroom across all 66 SLAs) and `nop = 0.0` (`4/5`) with zero exceptions while rejecting all 6 non-oracle controls (including `r0_winner` and two distinct competent baselines) with `0.0`.

---

## 1. Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Result | Evidence |
|---|---|---|
| Publication year | **PASS** | `pub_year = 2026` (*Nature Machine Intelligence* 8(2), 220–233, DOI `10.1038/s42256-026-01180-5`; 2025 arXiv `2507.01045v1`) in `seed_spec.json` |
| `paper.txt` (`>= 14,000` chars) | **PASS** | `61,199` bytes on disk |
| `paper.pdf` (valid PDF) | **PASS** | `3.8 MiB`, valid `%PDF-1.7`, 15 pages (`pdfinfo` verified) |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` = `a699d8909541a4ac1a629bebd5e13148df70b60b` (exact match to `seed_spec.json` and `PROVENANCE.md`) |
| `PROVENANCE.md` mapping | **PASS** | Maps concrete paper sections, figures, and tables (Figs 1–4, 6–8; Tables 1–3) to exact upstream repo files/lines (`network/model.py`, `utils/preprocess.py`, `utils/extract_*_feature.py`) and clearly distinguishes upstream mechanisms from synthetic Round 0/1 engineering extensions |
| Critical-path source integration | **PASS** | `environment/network/backbone.py` preserves upstream `FeedForward`, pair-masked `Attention`, `Transformer`, and `Encoder`; `environment/network/model.py` preserves upstream `ChannelWiseLinear` verbatim (LF-normalized); frozen `network/receiver.npy` (`56,149` flat `<f4` weights) runs on every beat and is enforced via `zero_tokens` & `zero_readout` interventions (`ctrl2_bypass` scores `0.0`) |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Regex scan across `tasks/bme-180-naturemachin-cardiac-health-assess/`**: **0 matches** for paper title, authors (`Xiao Gu`, `guxiao`), venue (`Nature Machine Intelligence`, `naturemachin`), DOI (`10.1038`, `42256-026-01180`), arXiv/bioRxiv IDs (`2507.01045`), GitHub/GitLab URLs, model acronym (`CSFM`), dataset figures (`1.7 million`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Binary payload audit (`network/receiver.npy`)**: Pure NumPy v1.0 header `{'descr': '<f4', 'fortran_order': False, 'shape': (56149,)}` (`224,596` payload bytes), zero pickled objects or metadata.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 1200.0`, `agent.timeout_sec = 3600.0`.
- **Public SHA-256 integrity**: All 9 public files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, `environment/network/{__init__.py,backbone.py,model.py,receiver.npy}`) match `PUBLIC-HANDOFF.md` byte-for-byte, and `network/model.py` lines 1–35 match `MODEL_PREFIX_SHA256 = f09ce13334241542d3cc7443290fe024c9368911ca471d49615bf3a6a8d3bf73`.

---

## 3. Real-BME-Systems Authenticity & Anti-Shortcut Gate (PASS)

- **Authentic BME computation**: Genuine 250 Hz wearable dual-ECG + optical PPG patch-transformer receiver and beat-causal 12-lead inverse ECG reconstruction coupling 3D cardiac dipole lead fields, exact Einthoven & Goldberger limb-potential conservation (`<= 1e-5 mV`), physiological effort-lagged repolarization hysteresis (`h_n = 0.8 h_{n-1} + 0.2 e_n`), piecewise beat-clock warps (`D, S, Q, P`), unannounced strap reorientation / shared front-end gain switches, and four two-beat complete electrical outages requiring PPG-guided state continuity.
- **Container & runtime compliance**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins single-threaded BLAS/OMP/MKL, runs 100% offline deterministically, and stays well within `<= 3 GiB` RAM (`1200.02 MiB` combined parent + worker peak RSS on oracle).
- **Anti-shortcut & oracle honesty**: Not self-fuzzable or trivially self-certifiable; `CONTRACT.md` specifies the physical generative/acquisition conventions and grading axes without leaking closed-form solver recipes. `solution/solve.sh` + `solution/estimator.py` preserves the exact 35-line prefix of `network/model.py`, never reads `/tests/`, uses only causal per-beat inputs, and completes in `61.053 s` (`19.2×` below the `1170 s` internal budget).
- **Timeout & crash hardening**: `tests/test.sh` wraps `python3 -I /tests/verify.py` in `timeout -k 10 1170` with structured fallback generation of `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`0.0`).

---

## 4. Contract Fairness & Ground-Truth Spot-Check (PASS)

Spot-checked `tests/generator.py`, `tests/verify.py`, and `tests/worker.py` line-by-line against `environment/CONTRACT.md`:
1. **Piecewise clock & Catmull-Rom interpolation (`generator.py:181-220, 366-378`)**: Catmull-Rom cubic formula, linear effort interpolation over `-1 + k/4` (`k in [0, 9)`), piecewise linear knots `[0, 36, 50-20S, 90+20S, 126+Q, 199+Q] -> [0, 36, 50, 90, 126, 199]`, repolarization blend `b = clip((v-90)/12, 0, 1)`, and `h_n = 0.8 h_{n-1} + 0.2 e_n` match `CONTRACT.md` 1:1.
2. **Wearable mixing, artifacts & erasures (`generator.py:379-425`)**: Ascending-ID two-axis rotation `G * diag(1+δ₁, 1+δ₂) * R(θ) * [Y₁, Y₂]ᵀ`, shared optical gain `G * (1 + opt_bias + N(0, 0.01))`, all `Rotation`/`Motion`/`Loss` and `Gradual`/`Moderate`/`Brisk` table parameters, 4 disjoint two-beat electrical outages, retained QRS patches `2,3` outside bursts, retained PPG patches `3..6`, pre-encode zeroing, and 6-way channel ID permutation match `CONTRACT.md` 1:1.
3. **Metric formulas, physical constraints & all 66 SLA ceilings (`verify.py:55-68, 224-247, 480-540`)**: `Wave`, `Slope` (`diff[:, 41:106] - diff[:, 40:105]`), `Excursion` (`[40, 106)`), `ST` (`[102, 116) - [4, 14)`), `T` (`[116, 188) - [4, 14)`), `Outage` (8 silent beats), `|X| <= 4.0 mV`, limb identities `<= 1e-5 mV`, and all 66 float64 SLA upper bounds match `CONTRACT.md` 1:1.
4. **Causal isolation (`worker.py` + `verify.py`)**: Isolated `python3 -I /tests/worker.py` enforces zero-lookahead beat-by-beat binary RPC, input immutability, stdout cleanliness, fresh-instance exact 4-beat prefix replay (run after the full 576-recording stream to also verify cross-recording isolation), and `zero_tokens` / `zero_readout` interventions.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Discrimination Matrix (PASS)

All receipts and Round 1 controls were executed **after** the final freeze of `tests/generator.py` and `tests/test.sh` (`2026-12-30 16:26:26 +0800`):

- **Native Harbor 0.28.0 `oracle`** (`synth/b-verify-jobs/bme-180-naturemachin-cardiac-health-assess-oracle/bme-180-naturemachin-cardiac-hea__TMB7CTD`, finished `16:29:55`):
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `counts = 80 / 80 pass (0 fail)`.
  - Runtime: `61.053 s` (`<= 1170 s`); Combined peak RSS: `1200.02 MiB` (`512.17 + 687.85 MiB <= 3072 MiB`).
  - **All 66 SLA headrooms `>= 15%`**: minimum **`16.07%`** (`sla:I + V2:Wave` = `8.6112 / 10.26 µV`), second lowest **`17.28%`** (`sla:I + II:T` = `3.7970 / 4.59 µV`), maximum **`34.32%`** (`sla:V2 + V5:ST` = `4.3543 / 6.63 µV`).
- **Native Harbor 0.28.0 `nop`** (`synth/b-verify-jobs/bme-180-naturemachin-cardiac-health-assess-nop/bme-180-naturemachin-cardiac-hea__swekLDd`, finished `16:30:33`):
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `counts = 4 / 5 pass` (`interface:zero_calibration_smoke` fails `NotImplementedError`).
- **Round 1 Discrimination Controls** (all verified on disk under `authoring/.../b-controls/r1/`, timestamps `16:26–16:36`):
  - `out_nop`: `reward = 0.0` (`4/5`)
  - `out_ctrl2_bypass` (standalone bypass): `reward = 0.0` (`12/80`, fails `causality_and_interventions` + all 4 SLA families)
  - `out_ctrl3_decoupled_static`: `reward = 0.0` (`12/80`, fails `causality_and_interventions` + all 4 SLA families)
  - `out_ctrl4_strong_competent`: `reward = 0.0` (`71/80`, fails 9 checks across all 4 SLA families)
  - `out_a_strong_competent`: `reward = 0.0` (`71/80`, fails 9 checks across all 4 SLA families)
  - `out_r0_winner` (Round 0 winning strategy): `reward = 0.0` (`14/80`, fails all 66 SLA checks across all 4 SLA families)
- **Docker hygiene**: Zero residual `bmebench-b-bme-180-*` images remain on disk.

---

## 6. Final Decision

Zero defects across Role A and Role B. Approved for **`ready_for_luna`** with score **95 / 100**.
