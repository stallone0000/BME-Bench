# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

**Task ID:** `bme-166-neurips-mage-towards-generalizable`  
**Theme / Stack:** `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)  
**Verdict:** **`ready_for_luna`**  
**Audit Score:** **`97 / 100`**  
**Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding Audit (PASS)

| Check | Status | Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | PASS | `seed_spec.json` (`pub_year: 2026`, NeurIPS 2026, `arXiv:2611.09928v2`). |
| `paper.pdf` valid PDF on disk | PASS | `PDF document, version 1.7`, 35 pages, SHA-256 `5d3538729508cda7...` matches `PROVENANCE.md`. |
| `paper.txt` exists & `>= 14,000` chars | PASS | `110,492` bytes (`3,030` lines), SHA-256 `bce3fa98350b834d...` matches `PROVENANCE.md`. |
| `PROVENANCE.md` section-to-file map | PASS | Concrete mapping of §3.1–§3.4, §4.1, and App B–D to `downstream/backbones/mage.py`, `pretrain/modelling_pretraining.py`, `pretrain/engine_pretraining.py`, `downstream/modules/mage_ft.py`, `ckpts/mage.ckpt`, and `preprocessing/pretrain/prepare_pretrain.py`. |
| `upstream-repo/` exact `head_sha` | PASS | `git rev-parse HEAD` == `7afdd50935b5953bf15ba3af02f1f3988bd86154` (exact match to `seed_spec.json`); upstream `mage.py` (`da794a37...`) and `mage.ckpt` (`cd5fbec7...`) SHA-256 verified. |
| Critical-path upstream integration | PASS | `environment/backbone.py` integrates all 10 cleaned classes from `downstream/backbones/mage.py` (`RotaryEmbedding`, `FullAttention`, `AttentionLayer`, `SignalTimeBlock`, `SignalChannelBlock`, `ChannelTimeSignalEncoderLayer`, `ChannelTimeSignalEncoder`, `PatchEmbedding`, `SignalAggregator`, `MultiScalePatchEmbedding`). `environment/frozen.bin` (`2,652,044` bytes) + `layout.json` pack the exact `449` tensors (`663,006` elements) from `ckpts/mage.ckpt` (`round-2/weights.log`: `449 663006 bit-exact`). Role B proved `standalone_bypass == 0.0` (pooled voltage error `724,996 ppm` vs `137 ppm` ceiling). |

---

## 2. Day-1 Anonymity & Zero Provenance / Infrastructure Leak Audit (PASS)

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`):** Regex audit for paper title, model acronym (`MAGE`), all 10 authors, NeurIPS, arXiv/bioRxiv/DOI, GitHub/GitLab URLs, licenses, and emails returned **zero leaks** (the only substring hits for `mage` were `scipy.ndimage` in `smoke.py` and `damaged`/`undamaged` in `CONTRACT.md`; `backbone.py` scan returned `[]`).
- **Entire task directory (`tasks/bme-166-neurips-mage-towards-generalizable/`):** Regex audit for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero matches**.
- **`task.toml` compliance:** `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Workspace hygiene:** Only the 15 clean task files exist under `tasks/bme-166-neurips-mage-towards-generalizable/`; no stray `README.md` or temporary files.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit (PASS)

- **Domain authenticity:** Genuine neuro-engineering (`T07_NRE`) causal streaming inverse problem on 19-channel 10-20 scalp EEG (200 Hz, 4 s epochs). Couples 40% structured burst erasures, 0.5–75 Hz spectral band-limitation, per-block `[1,4,6,4,1]/16` smoothing, non-stationary fractional timing skew `d` and contact loading `a`, a 19-lead shared 7–14 Hz active reference canceller `R = 0.68 tanh(C/0.8)`, persistent cross-epoch differential state `H` (4–16 Hz) and nonlinear `asinh` compressor state `G`, frozen multi-scale neural patch embeddings (`MultiScalePatchEmbedding`), mixed-precision packetization, unreported 2-of-11 high-precision and 10–20% low-precision packet damage (`sigma = 0.22`), and unreported circular-buffer shifts `s in 0..10`. Graded across voltage, 18-pair longitudinal bipolar slope, 8–30 Hz rhythm, local peak, and full 6-layer frozen attention encoder + aggregator representation fidelity.
- **Container & runtime:** `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins single-threaded BLAS/OpenMP/MKL env vars, and runs 100% offline deterministically on CPU with peak RSS `628.42 MiB` (`<= 3072 MiB` cap) and total verification time `71.49 s` (`<= 560 s` budget; `8.39x` margin under Harbor's `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Non-triviality & anti-shortcut:** Non-convex coupled multi-lead nonlinear inverse problem (through Conv1d/GroupNorm/GELU/LayerNorm/rFFT patch embedder, `asinh`, `tanh` shared reference, discrete circular shift, and sparse outliers). Not self-fuzzable or self-certifiable convex KKT.
- **No recipe leakage in `CONTRACT.md`:** `CONTRACT.md` specifies only the forward physical/signal measurement model, hard invariants, streaming causality/resource rules, exact metric definitions, and 30 SLA ceilings—zero solver hints (no mention of reverse-mode Jacobians, Schur complement, or annealing schedules).
- **Fairness & oracle headroom:** Every evaluated check in `tests/` is explicitly specified in `instruction.md` + `CONTRACT.md`. Across all 30 SLA ceilings, oracle headroom ranges from **`19.19%`** (minimum: `40,40,44` rhythm, `42.51` vs `52.6 ppm`) to **`38.21%`**, well above the `>= 15%` fair-headroom requirement.
- **Non-cheating oracle (`solution/solve.sh` + `solution/inverse.py`):** Verified clean general-purpose coupled Schur-complement Gauss-Newton + reverse-mode `PatchEmbedding` Jacobian + annealed shift/outlier IRLS + causal `H, G` tracking; zero reads of `/tests/` or hardcoded inputs.
- **Role B discrimination receipts (`b-controls/v2`):** Independently verified JSON receipts confirming all 7 non-oracle controls score `0.0`:
  - `nop`: `0.0` (`8/15`)
  - `standalone_bypass`: `0.0` (`17/47`, pooled voltage `724,996.07 ppm`)
  - `decoupled_static`: `0.0` (`17/47`, pooled voltage `176,014.77 ppm`)
  - `strong_competent` (PyTorch L-BFGS + full physics + shift search + Huber): `0.0` (`17/47`, pooled voltage `171,590.52 ppm`)
  - `strong_competent_baseline` (analytical-Jacobian Gauss-Newton + shift search + IRLS + state tracking, lagged active reference without Schur coupling): `0.0` (`18/47`, pooled voltage `206.02 ppm` vs `137 ppm` ceiling, failing 29/30 SLAs across all 5 SLA families)
  - `two_epoch_history`: `0.0` (`17/47`, pooled voltage `145,702.72 ppm`)
  - `r1_winner` (prior round winning `gpt-6.2-sol medium` submission): `0.0` (`17/47`, pooled voltage `823,247.27 ppm`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run Required)

Both Harbor jobs ran *after* the latest modification to `tasks/bme-166-neurips-mage-towards-generalizable/` (`2026-12-30 14:27:03+08:00` = `06:27:03Z`) with identical `task_checksum` (`2f4c2a1f1acc97f781825e22ae3b91bc2ab840045c1ad7dabd0adfbd8885f802`):

- **Oracle (`bme-166-neurips-mage-towards-generalizable-oracle`, `06:34:38Z`–`06:36:09Z`):**
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `47/47` checks passed across all 8 families; pooled errors `108.59 / 84.36 / 41.37 / 314.65 / 27.57 ppm`; worst-period errors `118.58 / 93.00 / 45.02 / 345.40 / 29.90 ppm`; `total_elapsed_sec = 71.49 s`, `max_call_sec = 2.11 s`, `peak_rss_mib = 628.42 MiB`.
- **Nop (`bme-166-neurips-mage-towards-generalizable-nop`, `06:36:23Z`–`06:36:45Z`):**
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `8/15` checks passed, `7` failed (`NotImplementedError: missing EEG receiver`), `total_elapsed_sec = 2.06 s`, `peak_rss_mib = 536.30 MiB`.

---

## 6. Independent Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Static Integrity & Frozen Prefix (`verify_hidden.py` vs `environment/`):** Verified exact SHA-256 matches for `instrument.py`, `layout.json`, `frozen.bin`, and the exact `34,823`-byte frozen prefix of `backbone.py` ending in `    # Receiver extension\n`.
2. **Two-Radio Forward Physics (`hidden_eeg_gen.py` lines 552–582 vs `CONTRACT.md` Steps 1–5):** Verified exact match for `[1,4,6,4,1]/16` `mode="reflect"` smoothing (`-2,-1,200,201 -> 1,0,199,198`), endpoint-repeated skew/loading (`d*(U[i+1]-U[i-1])/2 + a*(U[i+1]+U[i-1]-2.45*U[i])`), shared active reference `R = 0.68*tanh(C/0.8)` on 200-pt rFFT bins `7..14`, `W = V - (0.90+a)*R - H`, `F = float32(asinh((0.55+G)*W)/(0.55+G))`, and post-transmission causal updates for `H` (`0.62*H + 0.19*P(X - mean_channels(X))`, bins `16..64`) and `G` (`0.70*G + 0.30*mean(V^2/(1+V^2))`).
3. **High-Precision Circular Buffer & Packet Damage (`hidden_eeg_gen.py` `_hp_slot_map`, lines 608–645 vs `CONTRACT.md` Transmission):** Verified exact 11-slot ordering (`4` packets at `g=0`, `4` at `g=1`, `3` at `g=2`), 2-of-11 HP damage + `Uniform[0.10,0.20]` LP damage (`sigma=0.22`), and cyclic shift `logical i -> received (i+s) mod 11` with `indices`/`sigma` kept in logical order.
4. **Five Fidelity Metrics & 30 SLA Ceilings (`hidden_eeg_gen.py` `score_epoch`, `CEILINGS` vs `CONTRACT.md` Scoring):** Verified exact match for masked voltage MAE, 18-pair longitudinal bipolar slope across the 5 named chains, 8–30 Hz rhythm (bins `32..120`), 50-sample tile max local peak, clean-weighted untouched `Instrument(800)` representation MAE, and all 30 SLA ceilings.

---

## Final Decision

All mandatory iron laws, anonymity checks, real-systems authenticity requirements, baseline discrimination proofs, Harbor 0.28.0 receipts, and contract-to-verifier spot-checks pass with zero defects. **Approved as `ready_for_luna` (`score: 97`).**
