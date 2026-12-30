# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-166-neurips-mage-towards-generalizable`

- **Task ID**: `bme-166-neurips-mage-towards-generalizable` (`T07_NRE`, stack `neuro-signal`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict 2025–2026 Paper + Official Repo Verification

| Check | Evidence | Status |
|---|---|---|
| Publication year in `{2025, 2026}` | `seed_spec.json`: `pub_year = 2026`, NeurIPS 2026 (`arXiv:2611.09928v2`) | PASS |
| `paper.pdf` exists & valid PDF | `authoring/.../paper.pdf`: valid PDF v1.7 (35 pages), SHA-256 `5d3538729508cda75fa496e41f63af53296fc1020334c77336e4f4c3e4f238c0` | PASS |
| `paper.txt` exists & `>= 14,000` chars | `authoring/.../paper.txt`: **110,492 bytes**, SHA-256 `bce3fa98350b834d336ee4051802faf6a1ecac4e99aade32fe7e44b618e44ba3` | PASS |
| `PROVENANCE.md` maps paper to repo | Maps §3.1 (1), §3.2 (2)–(3), §3.3 (4), §3.4.1–3.4.2 (5)–(10), §4.1, App B/C/D to `downstream/backbones/mage.py`, `pretrain/modelling_pretraining.py`, `pretrain/engine_pretraining.py`, `downstream/modules/mage_ft.py`, `ckpts/mage.ckpt`, and `preprocessing/pretrain/prepare_pretrain.py` with verified SHA-256 digests | PASS |
| `upstream-repo/` exists & exact `head_sha` | `git -C upstream-repo rev-parse HEAD == 7afdd50935b5953bf15ba3af02f1f3988bd86154` (exact match with `seed_spec.json`) | PASS |
| Substantive source & weight integration on critical path | `environment/backbone.py` (1,023 lines) directly preserves the upstream multi-scale Conv1d/GroupNorm/GELU/rFFT `PatchEmbedding` / `MultiScalePatchEmbedding`, `ChannelTimeSignalEncoder`, and `SignalAggregator`. Independently verified inside `bmebench-base-neuro-signal:arm64` that **all 449 tensors (`663,006` elements) in `environment/frozen.bin` + `environment/layout.json` are bit-exact with `upstream-repo/ckpts/mage.ckpt`**. `standalone-bypass` fails `0.0` by 1,167×–3,690×. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Full recursive regex scan across `tasks/bme-166-neurips-mage-towards-generalizable/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) plus targeted scans of `layout.json` and `strings frozen.bin`:
  - **Zero** leaks of paper title, authors, venue, DOI, arXiv/bioRxiv IDs, or GitHub/GitLab/HTTP URLs.
  - **Zero** leaks of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `task.toml` specifies `author_name = "BME-Bench"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and contains **no** `[verifier.environment]`.
  - No `__pycache__` or stray control files inside `tasks/bme-166-neurips-mage-towards-generalizable/`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Multi-channel 10-20 scalp EEG waveform recovery (`19` leads, `200 Hz`, `4 s` epochs, `0.5–75 Hz` bandlimited) from `40%` burst erasures (`20/50` samples per patch) coupled to noisy, unequal-precision, packet-damaged multi-scale neural front-end features (`MultiScalePatchEmbedding` at 50/100/200-sample scales with temporal Conv1d/GroupNorm/GELU/LayerNorm + forward-normalized rFFT spectral projection) computed on a blockwise 5-tap smoothed copy, evaluated on waveform voltage, slope, 8–30 Hz rhythm DFT, 50-sample local peaks, and full frozen `Instrument(800)` clean-weighted representation alignment (`ChannelTimeSignalEncoder` + `SignalAggregator`).
- **Environment & Determinism**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline on CPU deterministically (`det_max_diff = 0.0`), peak RSS `593.75 MiB` (`<= 3072 MiB`), verifier wall time `26.18 s` (`22.9×` margin inside `600 s`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit

- **No Recipe Leakage & Non-Triviality**: `CONTRACT.md` specifies only the generative forward acquisition physics, interface, hard integrity limits, and scoring formulas — zero solver recipes (no QR nullspace, Gauss-Newton IRLS, continuation noise floor, or 2-of-11 partition pruning hints). Not self-fuzzable or self-certifiable convex KKT.
- **Oracle Integrity**: `solution/solve.sh` patches only the receiver extension below `    # Receiver extension` in `backbone.py` with `solution/inverse.py`, never reads `/tests/`, and uses pure numerical linear algebra + reverse-mode Jacobians of the frozen front end.
- **Fair Headroom (`>= 15%` on every continuous axis)**:
  - Pooled: `voltage` `+30.72%`, `slope` `+35.98%`, `rhythm` `+32.62%`, `local_peak` `+25.56%`, `representation` (binding) **`+17.34%`**.
  - Per-regime (`R01`–`R12`): minimum axis headroom ranges from **`+23.15%`** (`R10`) to **`+45.78%`** (`R06`).
- **Wrong-Control Discrimination (5 Controls Verified from `b-controls/result_control*.json`)**:
  - `control1_nop`: `reward = 0.0` (`1/16` pass)
  - `control2_standalone_bypass`: `reward = 0.0` (`3/16` pass, pooled rep `0.0941` vs `0.0000255`)
  - `control3_decoupled_l2`: `reward = 0.0` (`3/16` pass, pooled rep `0.1274`)
  - `control4_strong_competent` (118-DOF bandlimit nullspace + exact 5-tap + frozen `MultiScalePatchEmbedding` + 2-stage packet-level Cauchy L-BFGS): `reward = 0.0` (`3/16` pass across all 12 regimes / 6 families, pooled rep `0.0106`, 416× ceiling)
  - `control4b_irls_gn` (float64 exact Jacobian `torch.func.jacrev` Gauss-Newton + adaptive Huber IRLS on 118-DOF nullspace): `reward = 0.0` (`3/16` pass across all 12 regimes / 6 families, pooled rep `0.0691`, 2,710× ceiling)

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

- **Oracle (`synth/b-verify-jobs/bme-166-neurips-mage-towards-generalizable-oracle/bme-166-neurips-mage-towards-gen__ikmQHN5`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/grader.stderr`: `0 bytes`
  - `verifier/results.json`: `counts = {"total": 16, "pass": 16, "fail": 0}`, `wall_time_sec = 26.18`, `peak_rss_mib = 593.75`, `det_max_diff = 0.0`.
- **Nop (`synth/b-verify-jobs/bme-166-neurips-mage-towards-generalizable-nop/bme-166-neurips-mage-towards-gen__VJx4ziL`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `counts = {"total": 16, "pass": 1, "fail": 15}`, `wall_time_sec = 5.39`.

---

## 6. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md`

1. **5-Tap Blockwise Filter & Endpoint-Repetition Reflection**: `tests/regimes.py:smooth_second_stream` pads each 200-sample block as `[x[1], x[0], x[0..199], x[199], x[198]]` in `float64`, applies `[1, 4, 6, 4, 1]/16`, and casts to `float32`. Matches `CONTRACT.md` ("Local indices −2,−1,200,201 refer to 1,0,199,198... Accumulate in float64 and store F as float32") and matches `scipy.ndimage.convolve1d(..., mode='reflect')` in `smoke.py`.
2. **0.5–75 Hz Bandlimit & Standardization**: `tests/regimes.py:_bandlimit_and_standardize` keeps rFFT bins `2..300` (`0.5..75.0 Hz` at `df = 0.25 Hz`), zeroing the `202` stopband real DOFs (`DC`, `0.25 Hz`, `75.25..99.75 Hz`, `100 Hz`), removes mean, normalizes by population std, and rounds once to `float32`. Exact match with `CONTRACT.md`.
3. **Rhythm Metric & Representation Metric**: `tests/hidden_grader.py:_compute_metrics` computes unwindowed length-800 `np.fft.rfft` keeping bins `32..120` inclusive (`8–30 Hz`) with `irfft` (`/800`), and computes clean-weighted MAE of full untouched `Instrument(800)` encoder codes on the original unsmoothed grid. Exact match with `CONTRACT.md`.
4. **2-of-11 High-Precision Packet Damage & `R`-Scaled vs Pooled Ceilings**: `tests/regimes.py` enumerates exactly `4 + 4 + 3 = 11` high-precision 4-word packets per `(epoch, channel, 1-second block)`, damages exactly 2 uniformly without replacement with `N(0, 0.22^2)` + `float32` cast, sets `R = sigma[0][0] / 6.3e-6`, compares `metric / R <= BASE_CEILINGS` per regime, and compares unscaled 12-regime means `<= POOLED_CEILINGS`. Exact match with `CONTRACT.md`.
5. **Static Checksums**: Verified live `sha256sum` of `instrument.py`, `layout.json`, `frozen.bin`, and the `34,822`-byte `backbone.py` prefix match `EXPECTED_SHA256` and `BACKBONE_PREFIX_SHA256` in `tests/hidden_grader.py` verbatim.
