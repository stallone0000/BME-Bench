# Role C Independent Engineering, Real-Systems & Anonymity Audit — Round 2

- **Task ID**: `bme-166-neurips-mage-towards-generalizable` (`T07_NRE`, `neuro-signal`, CPU-only `linux/arm64`)
- **Audit Verdict**: **`ready_for_luna`**
- **Audit Score**: **`97 / 100`**
- **Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **`seed_spec.json`**: `pub_year = 2026` (`NeurIPS 2026`, arXiv:2611.09928v2, *"MAGE: Towards Generalizable Multi-timescale EEG Representations"*), `repo_url = https://github.com/kietdoan/mage`, `head_sha = 7afdd50935b5953bf15ba3af02f1f3988bd86154`.
- **Full-Text Paper on Disk**:
  - `authoring/.../paper.txt`: **110,492 bytes** (`>= 14,000` chars requirement met; SHA-256 `bce3fa98350b834d336ee4051802faf6a1ecac4e99aade32fe7e44b618e44ba3`, matches `PROVENANCE.md`).
  - `authoring/.../paper.pdf`: Valid **PDF 1.7, 35 pages** (SHA-256 `5d3538729508cda75fa496e41f63af53296fc1020334c77336e4f4c3e4f238c0`, matches `PROVENANCE.md`).
- **Official Upstream Repository & Critical-Path Source Integration**:
  - `authoring/.../upstream-repo` exists at exact `HEAD = 7afdd50935b5953bf15ba3af02f1f3988bd86154`.
  - `PROVENANCE.md` explicitly maps paper sections & equations (§3.1–§3.4, §4.1, App. B/C/D) to upstream files (`downstream/backbones/mage.py`, `pretrain/modelling_pretraining.py`, `pretrain/engine_pretraining.py`, `downstream/modules/mage_ft.py`, `ckpts/mage.ckpt`).
  - `environment/backbone.py` (1,023 lines) embeds the authentic upstream neural architecture (`FullAttention`, `AttentionLayer`, `PatchEmbedding`, `MultiScalePatchEmbedding`, `ChannelTimeSignalEncoder`, `SignalAggregator`), and `environment/layout.json` + `environment/frozen.bin` (449 tensors, 663,006 elements, exact 2,652,044 bytes across `patch_embed` [58], `encoder` [344], `aggregator` [47]) match upstream `ckpts/mage.ckpt` bit-for-bit (`r2/model.log`).
  - Critical-path integration is proven non-bypassable: `control2_standalone_bypass` (ignoring `MultiScalePatchEmbedding`) fails `0.0` (`16/58`, pooled voltage `111,985.34 ppm` vs `132.0 ppm` ceiling, ~848× over ceiling).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Full-Tree Scan (`tasks/bme-166-neurips-mage-towards-generalizable/`)**:
  - Audited all 13 files (`instruction.md`, `task.toml`, `environment/*`, `solution/*`, `tests/*`), including binary `strings` scan on `environment/frozen.bin`.
  - **Zero** leaks of paper title, authors, venue (`NeurIPS`), DOI, arXiv/bioRxiv ID, GitHub/GitLab URL, or system identifier (`MAGE` / `mage` — grep returned only English words `damage`/`damaged` and `scipy.ndimage`).
  - **Zero** leaks of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
  - Confirmed **no `[verifier.environment]`** section.
  - Task directory tree is clean (no stray files, caches, or temporary artifacts).

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering System**:
  - Grounded in multi-timescale 19-lead 10–20 scalp EEG representation learning, formulated as a coupled, strictly causal streaming inverse telemetry problem:
    1. Burst-erased 200 Hz 4-second scalp EEG epochs (320 erased samples per lead across non-periodic 3–8/9–10 bursts) constrained to exact `[0.5, 75] Hz` DFT bandlimitation and exact per-lead unit-energy conservation (`|mean(Y^2) - 1| <= 2e-7`).
    2. Auxiliary radio forward chain applying reflected 5-tap smoothing `[1,4,6,4,1]/16`, unreported time-varying per-lead/per-block fractional timing skew `d` and contact loading `a` (AR(1) `0.70/0.30` drift with unflagged `0.18` resets and period resets at epochs `0, 4, 8`), and persistent cross-epoch common-average-referenced `4–16 Hz` predictor `H`.
    3. Nonlinear multi-scale temporal-convolution + GroupNorm + GELU + LayerNorm + rFFT-magnitude feature extraction (`MultiScalePatchEmbedding`, scales `p = 50, 100, 200`) corrupted by 1,000× heteroscedastic noise and an unflagged 2-of-11 high-precision packet damage budget (`sigma_dmg = 0.22`) plus `10–20%` low-precision packet damage.
    4. Full frozen 6-layer `ChannelTimeSignalEncoder` + `SignalAggregator` readout evaluation in untouched parent reference `Instrument(800)`.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`, and copies workspace cleanly.
  - 100% offline, CPU-only, bitwise deterministic (`np.array_equal` verified across fresh `Instrument(800)` instances), peak RSS `569.1 MiB` (`<= 3072 MiB` limit).
  - Verified no stray Docker verification tags remain (`bmebench-base-neuro-signal:arm64` only).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Not Self-Fuzzable / Not Convex KKT / No Recipe Leak**:
  - Strongly non-convex coupled inverse problem over neural features, unknown hardware parameters `(d, a)`, unflagged combinatorial packet corruption, and causal streaming state `H`.
  - `environment/CONTRACT.md` specifies only the measurement physics, stream lifetime, noise/damage laws, hard invariants, scoring metrics, and thresholds — zero closed-form solver recipes are leaked.
- **No Oracle Cheating**:
  - Inspected `solution/solve.sh` and `solution/inverse.py`: `solve.sh` injects `inverse.py` strictly below `    # Receiver extension` in `/workspace/backbone.py`; `inverse.py` accesses no `/tests/` files, external data, or network, and leaves all frozen model parameters/buffers intact.
- **100% Fairness & Headroom**:
  - Every hard constraint, coordinate convention, forward formula, scoring metric, and ceiling is explicitly stated in `instruction.md` + `environment/CONTRACT.md`.
  - Oracle achieves **`+16.30%` to `+26.58%`** headroom across all 15 continuous SLA metrics (all 10 worst-recording/pooled limits in `+16.30%` to `+21.74%`), `10.62×` timeout headroom (`56.51 s` vs `600.0 s`), and `1.77 s` max single-call latency (`<= 180 s`).
- **Wrong-Control Discrimination (Verified Against `b-controls/r2_result_*.json`)**:
  - All 6 independent wrong controls fail **`0.0`** cleanly:
    1. `control1_nop`: `0.0` (`5/7`, starter `NotImplementedError`)
    2. `control2_standalone_bypass`: `0.0` (`16/58`, pooled voltage `111,985.34 ppm`, rep `58,465.39 ppm`, fails all 4 regimes & all 12 periods)
    3. `control3_decoupled_static`: `0.0` (`16/58`, pooled voltage `184,078.62 ppm`, rep `59,675.75 ppm`, fails all 4 regimes & all 12 periods)
    4. `control4a_strong_alternating` (competent alternating BCD without coupled Schur complement): `0.0` (`16/58`, pooled voltage `12,982.33 ppm`, rep `4,007.72 ppm`, max period ratio `108.29`, fails all 4 regimes & all 12 periods)
    5. `control4b_strong_cauchy_irls` (bug-free coupled Schur + SVD + exact band/energy + Cauchy IRLS without 2-of-11 budget): `0.0` (`16/58`, pooled voltage `502.41 ppm` [`3.81×`], rep `170.43 ppm` [`4.42×`], max period ratio `4.895` [`4.33×`], fails all 4 regimes & all 12 periods)
    6. `control5_r0_winner` (archived Round 0 winning strategy): `0.0` (`16/58`, pooled voltage `160,747.92 ppm`, rep `52,516.48 ppm`, fails all 4 regimes & all 12 periods)

---

## 5. Verified Native Harbor 0.28.0 Receipts (NO Redundant Re-Run Required)

Directly inspected Role B's native Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-166-neurips-mage-towards-generalizable-oracle/bme-166-neurips-mage-towards-gen__mu28uaq`)**:
  - Timestamps strictly newer than all files in `environment/`, `solution/`, and `tests/`.
  - `verifier/reward.txt = 1.0`, `result.json` has `exception_info: null`, `verifier_result = {'rewards': {'reward': 1.0}}`.
  - `verifier/results.json`: **`58/58` checks passed** across all 7 hidden families (`integrity_and_anti_bypass` 5/5, `determinism_and_instrument_isolation` 2/2, `regime_0_balanced` 9/9, `regime_1_high_skew` 9/9, `regime_2_high_load` 9/9, `regime_3_mixed_stress` 9/9, `pooled_accuracy_period_stability_and_resources` 15/15).
  - Key oracle metrics: worst-recording `(111.08, 49.51, 41.87, 318.31, 32.93) ppm`, pooled `(106.81, 47.61, 40.18, 307.60, 32.31) ppm`, max period ratios `(0.8378, 0.8446, 0.8296, 0.8431, 0.8555) <= 1.13`, `total_elapsed_sec = 56.51 s`, `max_call_sec = 1.77 s`, `peak_rss_mib = 569.1 MiB`.
- **Nop (`bme-166-neurips-mage-towards-generalizable-nop/bme-166-neurips-mage-towards-gen__dpMhfLt`)**:
  - Timestamps strictly newer than all task files.
  - `verifier/reward.txt = 0.0`, `result.json` has `exception_info: null`, `verifier_result = {'rewards': {'reward': 0.0}}`.
  - `verifier/results.json`: `5/7` passed (clean fail on starter `NotImplementedError`).

---

## 6. Direct Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Frozen Environment SHA-256 & Clean Reference Isolation (`tests/run_verifier.py:39–46, 70–91`)**:
   - Independently re-hashed `instrument.py`, `layout.json`, `frozen.bin`, and the exact `34,823`-byte `backbone.py` prefix through `    # Receiver extension\n`; all 4 hashes match `run_verifier.py` verbatim. Parent reference `Instrument(800)` executes strictly the verified clean prefix without importing candidate code; worker runs isolated over binary OS pipes with `/tests` stripped from `sys.path` and causal epoch-by-epoch release.
2. **Auxiliary Filter `V` & Persistent CAR Predictor `H` (`tests/workload.py:390–423`)**:
   - Reflected padding `(-2->1, -1->0, 200->199, 201->198)` with kernel `[1,4,6,4,1]/16`, endpoint-extended `U` with `V[i] = U[i] + d*(U[i+1]-U[i-1])/2 + a*(U[i+1]+U[i-1]-2.45*U[i])`, `F = float32(V - H)`, and `H_next = 0.62*H + 0.19*P_16..64(X - mean_channels(X))` using true `X` in `float64` match `CONTRACT.md` verbatim.
3. **2-of-11 High-Precision Packet Damage, Hard Constraints & 5-Axis Scoring (`tests/workload.py:471–595`)**:
   - Exact 11 high-precision packet descriptors per lead/200-sample block (`4 + 4 + 3`), 2-of-11 uniform-without-replacement corruption + `U[0.10, 0.20]` low-precision corruption with `sigma_dmg = 0.22` and float32 re-rounding match `CONTRACT.md` verbatim.
   - `validate_output_hard` (`float32`, `(1,19,800)`, finite, `np.array_equal` on observed samples, `max|Y| <= 12.0`, `max|mean(Y^2)-1| <= 2e-7`) and `score_epoch` (voltage on `M`, slope `t=0..798`, rhythm bins `32..120`, local peak over 50-sample tiles, representation weighted by `weights_X` on untouched `Instrument(800)`) match `CONTRACT.md` and ceiling tables (`141/62.5/53.5/405/41`, `132/58.5/50.5/380/38.6`, `1.13`) identically.

---

## Final Decision

All hard-reject, authenticity, anonymity, fairness, discrimination, and native Harbor 0.28.0 receipt checks pass with zero defects. Approved as **`ready_for_luna`** (score **97/100**).
