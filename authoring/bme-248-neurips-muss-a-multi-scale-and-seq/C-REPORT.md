# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-248-neurips-muss-a-multi-scale-and-seq`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU execution per `task.toml` and `CONTRACT.md`)
- **Audit Verdict**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication Year | `seed_spec.json`: `pub_year = 2026` (NeurIPS 2026, arXiv `2611.08086v2`) | PASS |
| Full-Text Paper Artifacts | `authoring/.../paper.txt` = **91,746 bytes** (`>= 14,000` chars); `paper.pdf` = **735,920 bytes**, verified `PDF document, version 1.7` | PASS |
| `PROVENANCE.md` Mapping | Maps §§2.2–2.4, §§3.1–3.4, §§4–5, Apps B/C/G/I/J and unnumbered equations to `muss/preprocess/alphagenome.py`, `muss/models/layers.py`, `muss/models/muss.py`, `muss/training.py`, `muss/evaluation.py`, and `tests/test_model_and_data.py`; documents `UPSTREAM-LICENSE` custody | PASS |
| Official Upstream Repo | `authoring/.../upstream-repo/` exists with `git rev-parse HEAD` = `599887a616e3d9e1d53b728fc4099f7187271c6f` (exact match to `seed_spec.json`) | PASS |
| Substantive Critical-Path Integration | `environment/layers.py` shares **229/230 (99.6%)** non-empty lines with `upstream-repo/muss/models/layers.py` (`GaussianRBF`, `PeakGeneDistanceBias`, `compute_peak_gene_dist`, `RotaryEmbedding`, `PeakSelfAttnLayer`, `CrossAttentionWithBias`, `PeakGeneLayer`, `PoissonCountHead`). `environment/encoder.py` shares **150/161 (93.2%)** non-empty lines with `upstream-repo/muss/models/muss.py` (`PanelEncoder`, `PanelGEXModel`). Forward-hook monitoring + alternate-calibration sensitivity probe prove `ctrl2_standalone_bypass = 0.0` | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/assay.py`, `environment/encoder.py`, `environment/layers.py`, `environment/smoke.py`; no task-root `README.md`):
  - Pattern scan for paper title, all 10 author surnames, venue (`NeurIPS`), upstream method/tool names (`MUSS`, `AlphaGenome`, `fairseq`), DOI, arXiv/bioRxiv IDs, and `http://`/`https://` URLs returned **zero matches**.
- **Full `tasks/bme-248-neurips-muss-a-multi-scale-and-seq/` tree**:
  - Pattern scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero matches**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering Computation**: Genuine computational & systems biology inverse problem coupling the real frozen chromatin-peak-to-gene-expression ISAB transformer (`PanelGEXModel`) via `assay.profiles` to spatial multiome reassembly across 3 independently permuted and randomly cropped/rotated/reflected RNA stacks, under ambient soup contamination, batch+field feature efficiency drift, cell-size/capture/dropout-patch/transcriptional-activity/reagent-drop depth nuisances, anisotropic Potts + isolated-cell tissue structure, and unmeasured held-out gene expression estimation.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline and deterministically on CPU (`gpus = 0` in `task.toml`).
  - Resource usage well inside limits: Harbor oracle peak `VmHWM = 692,372 KiB` (`676 MiB` vs `3,145,728 KiB` / `3 GiB` limit), verifier runtime `62.549 s` (`9.6x` below `600.0 s` timeout).

---

## 4. Anti-Shortcut, Fairness, & Oracle Integrity Audit (PASS)

- **Anti-Shortcut & Non-Triviality**: Not a self-fuzzable exact-output puzzle or convex KKT problem. `CONTRACT.md` specifies the data-generating observation model, coordinate/permutation conventions, integrity probes, and exact float64 scoring formulas without leaking the inference algorithm (no cavity BP/Potts update equations, no triangle contraction, no gain-shrinkage recipe).
- **Oracle Cleanliness (`solution/solve.sh`)**: Verified line-by-line. Pure scientific inference using `assay.profiles`, partially pooled feature-gain EM, cavity belief propagation with mobile-cell escape mixture, full-overlap relative-pose lookup tables, 3-round strip permutation triangle contraction, and joint 3-round pose marginalization + multi-mode fusion. Zero `/tests/` access, zero cheating, zero hardcoded seeds/answers.
- **Wrong-Control & Strong-Baseline Discrimination (`authoring/.../b-controls/r1/`)**:
  - `ctrl1_nop`: **0.0** (4/5, `NotImplementedError`)
  - `ctrl2_standalone_bypass`: **0.0** (4/5, caught by forward hooks on `model`, `encoder_layers[-1]`, `pred_head`)
  - `ctrl3_decoupled_naive`: **0.0** (14/31, fails 12/12 regimes & 5/6 pooled axes)
  - `ctrl4_strong_competent_baseline`: **0.0** (14/31, fails 12/12 regimes & 5/6 pooled axes)
  - `ctrl5_strong_lbp_bethe_baseline`: **0.0** (14/31, directly inspected `encoder.py`: genuinely competent batch-level gain EM + exact ATAC-RNA log-BF + depth correlation + Hungarian strip bijection + 8-iter damped Potts LBP + Bethe pairwise edges; still fails 12/12 regimes & 5/6 pooled axes with `link=0.2260`, `frame=0.5494`, `sparse=0.7628`, `heldout_rms=1.5396`, `false_bnd=0.4833`)
  - `ctrl6_r0_winner` (Round-0 `gpt-6.2-sol medium` winner): **0.0** (14/31, fails 12/12 regimes & 5/6 pooled axes with `link=0.7535`, `frame=0.8747`, `sparse=0.8838`, `heldout_rms=1.8674`, `false_bnd=0.3326`)

---

## 5. Independent Spot-Check of Hidden Verifier (`tests/verify_multiome.py`) vs `CONTRACT.md` (PASS)

1. **Source Integrity Hashes**: Independently recomputed SHA-256 of `environment/layers.py` (`9d5f332fe2...`), `environment/assay.py` (`dc22345cfc...`), and the exact 8,946-byte prefix of `environment/encoder.py` (`8614b8490e...`); all match `tests/verify_multiome.py` constants byte-for-byte.
2. **72-Pose Geometry & `assay.register` Convention**: Independently verified in Python across all 72 poses for both `H=3` and `H=6` that `verify_multiome.build_nat_to_tissue(H)` <-> `assay.register(x, j)` <-> the 3-step transformation in `CONTRACT.md` (column flip for `t>=4`, `t%4` CCW quarter turns `(r,c) -> (H-1-c,r)`, shift `+(floor(b/3)-1, (b%3)-1)`) are 100% mathematically identical.
3. **Strip Bijection Formula**: Verified `C = 72*d + j` and `r = W*floor(i/W) + ((i%W + d)%W)` in both `generate_batch` and `run_monitored_call` matches `CONTRACT.md` verbatim.
4. **Six Scoring Formulas, Aggregation, & Inclusive Ceilings**: Verified `compute_batch_losses`, per-regime 8-batch averaging (RMS for held-out expression with population `ddof=0` std `sigma[g]` and `H^2` factor), 12-regime unweighted pooling, and all 12 inclusive ceilings (`CEIL_POOL`, `CEIL_MAX_REGIME`) match `CONTRACT.md` exactly.
5. **Integrity Probes**: All 8 probes (`probe_tiny_example`, `probe_standard_12`, `probe_calibration_sensitivity`, `probe_high_ambient_035`, `probe_determinism_repeat`, `probe_zero_fields_missing_round`, `probe_capped_binary`, `probe_amplified_25x`) match `CONTRACT.md` specifications exactly.

---

## 6. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-248-neurips-muss-a-multi-scale-and-seq-oracle/bme-248-neurips-muss-a-multi-sca__w5YTDGZ`)**:
  - Timestamp: `2026-12-31T07:40:35Z`–`07:41:55Z` (strictly after `tests/verify_multiome.py` mtime `15:40:34 +0800`).
  - `verifier/reward.txt` = `1.0`, `result.json`: `exception_info = null`, `reward_valid = true`.
  - `verifier/results.json`: **31/31** cases passed across all 16 families (`source_integrity` 4/4, `integrity_probes` 8/8, `R01`–`R12` 12/12, `pooled_sla` 6/6, `resource_budget` 1/1), `peak_vmhwm_kib = 692,372`, `elapsed_sec = 62.549`.
  - **Fair Oracle Headroom (`>= 15%` on all 12 continuous SLAs)**:
    - Pooled: Link `+25.02%`, Frame `+23.22%`, Sparse `+17.18%`, Held-out RMS `+26.68%`, Boundary miss `+20.68%`, False boundary `+27.07%`.
    - Max-regime: Link `+31.21%`, Frame `+28.62%`, Sparse `+19.10%`, Held-out RMS `+31.26%`, Boundary miss `+27.50%`, False boundary `+26.72%`.
- **Nop (`bme-248-neurips-muss-a-multi-scale-and-seq-nop/bme-248-neurips-muss-a-multi-sca__yj92JWx`)**:
  - Timestamp: `2026-12-31T07:42:03Z`–`07:42:20Z`.
  - `verifier/reward.txt` = `0.0`, `result.json`: `exception_info = null`, `reward_valid = true`.
  - `verifier/results.json`: `4/5` passed; fails `probe_tiny_example` with `NotImplementedError`.

---

## Conclusion

All hard gates (full-text 2026 paper + official repo critical-path grounding, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut fairness, strong-baseline + R0-winner discrimination, exact `CONTRACT.md` alignment, and fresh native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts with `+17.18%` to `+31.26%` oracle headroom) pass with **zero real defects**. Approved as **`ready_for_luna`** (score **97/100**).
