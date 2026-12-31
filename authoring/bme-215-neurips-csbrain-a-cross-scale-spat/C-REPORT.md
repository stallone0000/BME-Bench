# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

**Task ID**: `bme-215-neurips-csbrain-a-cross-scale-spat`  
**Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)  
**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Defects**: None (`0`)

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding

- **Paper metadata** ([seed_spec.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-215-neurips-csbrain-a-cross-scale-spat/seed_spec.json)): *"CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding"*, NeurIPS **2025** (`pub_year = 2025`).
- **Full-text artifacts verified on disk**:
  - [paper.pdf](file:///data/shared/benchmarks/bme-bench/authoring/bme-215-neurips-csbrain-a-cross-scale-spat/paper.pdf): Valid PDF 1.5 (`%PDF-1.5`, 46 pages).
  - [paper.txt](file:///data/shared/benchmarks/bme-bench/authoring/bme-215-neurips-csbrain-a-cross-scale-spat/paper.txt): **155,994 bytes** (`>= 14,000` chars), full NeurIPS 2025 proceedings text confirmed.
- **Official repository verified**:
  - [upstream-repo](file:///data/shared/benchmarks/bme-bench/authoring/bme-215-neurips-csbrain-a-cross-scale-spat/upstream-repo): `origin = https://github.com/yuchen2199/csbrain`, `git rev-parse HEAD` = `185aee55b24d0410a830df8dd08d03f675616998` (exact match to `seed_spec.json` and `PROVENANCE.md`).
- **Provenance & substantive critical-path integration** ([PROVENANCE.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-215-neurips-csbrain-a-cross-scale-spat/PROVENANCE.md)):
  - Maps Paper §§2.1–2.4, Eqs. (1)–(7), Figs. 2–3, and Appendices B–F directly to `models/CSBrain.py`, `models/CSBrain_transformer.py`, `models/CSBrain_transformerlayer.py`, `pretrain_main.py`, `datasets/pretraining_dataset.py`, and `utils/util.py`.
  - [environment/recorder.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/environment/recorder.py) substantively integrates the upstream `PatchEmbedding`, `TemEmbedEEGLayer`, `BrainEmbedEEGLayer`, `EncoderLayer`, `RegionAttentionMaskBuilder`, `Encoder`, `Recorder`, `_weights_init`, `generate_area_config`, and 19-channel 10–20 topology (`LABELS`, `ORDER`, `REGIONS`) directly on the execution path.
  - Anti-bypass verified: Role B's `CallMonitor` checks both object identity (`id(m_called) == expected_id`) and minimum forward call counts across all 7 submodules (`root`, `patch_embedding`, `TemEmbedEEGLayer`, `BrainEmbedEEGLayer`, `encoder.layers[0..1]`, `proj_out`), defeating `standalone_bypass` (`copy.deepcopy(self)` shadow clone) with reward **0.0**.

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Zero provenance or host leaks**: Recursive regex scans across [tasks/bme-215-neurips-csbrain-a-cross-scale-spat/](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat) confirmed **0 matches** for paper title/acronyms (`CSBrain`), author names, venue (`NeurIPS`), URLs/DOIs/commit SHAs, upstream dataset names (`TUEG`, `Siena`, `HMC`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **SHA-256 public handoff integrity**: All 6 agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/recorder.py`, `environment/smoke.py`) match [PUBLIC-HANDOFF.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-215-neurips-csbrain-a-cross-scale-spat/PUBLIC-HANDOFF.md) hashes byte-for-byte. Zero symlinks or hidden files shipped in `tasks/.../`.
- **`task.toml` compliance** ([task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/task.toml)): `author_name = "BME-Bench"`, `category = "T07_NRE"`, `difficulty = "hard"`, `gpus = 0`, `memory_mb = 4096`, `verifier.timeout_sec = 1500.0`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Authentic neural engineering task**: Combines (1) diagnosing and repairing four real indexing/padding bugs in the upstream 19-channel cross-scale spatiotemporal EEG transformer (`ORDER` mask permutation, `INV_ORDER` output unpermutation, `TemEmbedEEGLayer` `[time, d_model]` view scrambling, and `_inter_window_attention` artificial padded tail keys/values) with (2) solving a coupled nonlinear 19-channel CAR scalp-EEG archive resynchronization and gap-imputation inverse problem under unknown per-bank circular buffer shifts (`d ∈ [-2, 2]`), unknown per-lead-patch log gains (`h ∈ [-0.4, 0.4]`), correlated multi-lead dropouts, non-stationary colored Gaussian cortical sources, and nonlinear neural encoder telemetry corrupted by unknown per-patch affine calibration `(a[p], b[p, f])`, Gaussian noise `sigma`, and sparse unflagged impulses (`<= 5%`, magnitude `3..13`).
- **Container hygiene** ([environment/Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/environment/Dockerfile)): Uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets deterministic thread env vars, runs 100% offline with zero network calls, and peak verifier worker RSS is **666.16 MiB** (`<= 3072 MiB` budget).
- **Clean reference solution**: [solution/solve.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/solution/solve.sh), [solution/repair.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/solution/repair.py), and [solution/inverse.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/solution/inverse.py) are self-contained, never access `/tests/`, and solve the inverse problem legitimately via cosine-domain marginal NLL synchronization + nonlinear encoder timing disambiguation + Schur-complement CG joint gain/source conditioning + primal-dual L-BFGS heavy-tailed packet fitting + exact ray/CAR feasibility projection.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit

- **No algorithm leakage**: [environment/CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/environment/CONTRACT.md) specifies only the physical/storage generative model, coordinate/DFT conventions, hard invariants, and acceptance tables—zero closed-form solver recipes are leaked.
- **Role B discrimination controls verified** (`authoring/.../b-controls/r1/out_*/results.json`):
  1. `nop` (Harbor native): **0.0** (`7/33` passed; fails firmware, hard invariants, all 5 regimes, pooled).
  2. `standalone_bypass`: **0.0** (`19/33` passed; caught by `id(m_called)` anti-deepcopy hook).
  3. `r0_winner` (Round 0 winning solver strategy from [HARBOR-SOL62M-R0.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-215-neurips-csbrain-a-cross-scale-spat/HARBOR-SOL62M-R0.json)): **0.0** (`19/33` passed; fails waveform/amplitude hard invariants and all 5 regimes + pooled).
  4. `decoupled_prior`: **0.0** (`25/33` passed; fails hard invariants and all 5 regimes + pooled).
  5. `strong_competent`: **0.0** (`27/33` passed; passes calibration, firmware, and hard edges, then fails all 5 regimes + pooled).
  6. `strong_cosine_decoupled_h`: **0.0** (`36/42` passed; ultra-strong solver with cosine-domain marginal synchronization and primal-dual packet fit that omits joint Schur `(h, source, packet)` coupling—fails all 5 regimes on `V` and pooled SLA).

---

## 5. Ground-Truth Spot-Check (`CONTRACT.md` vs `tests/`)

Three tricky hidden assertions were independently verified line-by-line against [environment/CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/environment/CONTRACT.md):

1. **Circular-buffer shift sign & waveform preservation**:
   - `CONTRACT.md` specifies `raw[0,c,p,j] = exp(h[c,p]) * X[0,c,p,(j - d[c%2,p]) mod 200]`. [tests/workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/workloads.py#L417-L419) uses `torch.roll(X[0, c, p], shifts=int(d[c % 2, p].item()), dims=0)`, which places `X[(j - d) % 200]` at index `j` (exact match).
   - [tests/run_verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/run_verifier.py#L354-L375) verifies bank-common `shift in (-2, -1, 0, 1, 2)`, `g = clamp(dot(u,y)/max(dot(u,u), 1e-30), 0.65, 1.52)` (cleanly enclosing `exp(±0.4) ∈ [0.6703, 1.4918]`), and float64 relative error `<= 1e-5` (exact match).
2. **Quantitative metrics `(W, V, D, S, B, Z)`, DFT normalization, bipolar chains & all 36 thresholds**:
   - [tests/run_verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/run_verifier.py#L397-L424) uses unnormalized `rfft(..., norm="backward")` on bins `8:31` (bins 8..30 inclusive) for `S`, exact 18 edges from the 5 named bipolar chains in [tests/ref_firmware.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/ref_firmware.py#L25-L36) for `B`, and float64 accumulation across all entries.
   - All 36 quantitative bounds in `REGIME_LIMITS` and `POOLED_LIMITS` in [tests/workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/workloads.py#L54-L62) match `CONTRACT.md` to 4 decimal places.
3. **Independent reference firmware conformance & masked gradient zeroing**:
   - [tests/ref_firmware.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-215-neurips-csbrain-a-cross-scale-spat/tests/ref_firmware.py) never imports `/workspace/recorder.py` or `/opt/factory.py`, directly implements mod-5 non-padded inter-window attention (`_inter_window_attention_exact`), transposed temporal conv axes (`_RefTemEmbedEEGLayer`), permuted mask + unpermuted output (`ORDER`/`INV_ORDER`), and checks `grad[mask] == 0.0` across 12 probes spanning `N ∈ {1,2,3,5,6,7,9,10,11,13,14,15}`.

---

## 6. Verified Native Harbor 0.28.0 Receipts (No Re-Run Needed)

Both native Harbor 0.28.0 receipts ran after the latest task file modification (`2026-12-31 15:51:28 +0800`), share identical `task_checksum` (`d89c0d4ff7af804d2927f4a3af8a3813b24c587852ee4da0842481c620887431`), and completed cleanly with `exception_info: null` and `reward_valid: true`:

- **Oracle** ([result.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-215-neurips-csbrain-a-cross-scale-spat-oracle/bme-215-neurips-csbrain-a-cross__KAj7JPj/result.json), [results.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-215-neurips-csbrain-a-cross-scale-spat-oracle/bme-215-neurips-csbrain-a-cross__KAj7JPj/verifier/results.json)):
  - `verifier/reward.txt` = **`1.0`**
  - **`58 / 58` checks passed** across all 9 hidden families (6 calibration, 12 firmware, 4 hard invariants/edges/repeat/RSS, 30 scored realizations + 5 regime SLAs, 1 pooled SLA).
  - Verifier runtime = **`233.68 s`** (`6.42×` headroom under `1500.0 s` verifier timeout), peak RSS = **`666.16 MiB`** (`<= 3072 MiB`).
  - Fair oracle headroom across all 36 metric cells: **`18.01%` to `62.71%`** (`>= 15%` everywhere; binding `V`/`Z` axes sit cleanly in `18.01%–28.22%`).
- **Nop** ([result.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-215-neurips-csbrain-a-cross-scale-spat-nop/bme-215-neurips-csbrain-a-cross__SKAeNLh/result.json), [results.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-215-neurips-csbrain-a-cross-scale-spat-nop/bme-215-neurips-csbrain-a-cross__SKAeNLh/verifier/results.json)):
  - `verifier/reward.txt` = **`0.0`**
  - **`7 / 33` checks passed** (8/9 families failed), `3.34 s` runtime, `632.3 MiB` peak RSS.

**Final Decision**: Approve **`ready_for_luna`**.
