# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-248-neurips-muss-a-multi-scale-and-seq`

**Verdict**: **`ready_for_luna`** | **Score**: **96 / 100** | **Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding Audit (PASS)
- **Publication Year & Source Assets**:
  - `seed_spec.json` records `pub_year = 2026` (`NeurIPS`, *"MUSS: A Multi-scale and Sequence-based Model for Single-cell Gene Regulation"*), `repo_url = https://github.com/lotfollahi-lab/muss_neurips26`, `head_sha = 599887a616e3d9e1d53b728fc4099f7187271c6f`.
  - `paper.pdf` exists on disk (dereferenced valid `PDF document, version 1.7`).
  - `paper.txt` exists on disk at **91,746 bytes** (well above the 14,000-character floor), containing full text (`arXiv:2611.08086v2 [cs.AI] 9 Dec 2026`).
  - `PROVENANCE.md` maps concrete paper sections (§2.2, §2.3, §2.4, §§3.1–3.2, §3.3, §3.4, §4, §5, Appendices B/C/G/I/J) and unnumbered display equations directly to upstream repository files (`muss/preprocess/alphagenome.py`, `muss/models/layers.py`, `muss/models/muss.py`, `muss/training.py`, `muss/data/unseen_seq.py`, `muss/evaluation.py`, `tests/test_model_and_data.py`) and documents license custody (`UPSTREAM-LICENSE`).
- **Upstream Repository Verification & Critical-Path Integration**:
  - `upstream-repo/` resolves to exact `HEAD = 599887a616e3d9e1d53b728fc4099f7187271c6f`.
  - Direct diff between `upstream-repo/muss/models/layers.py` (332 lines) and `tasks/.../environment/layers.py` (328 lines) confirms substantive verbatim integration of the upstream tensor operators (`GaussianRBF`, `NonLinear`, `PeakGeneDistanceBias`, `compute_peak_gene_dist`, custom adjacent-pair `RotaryEmbedding`/`_apply_rope_1d`, `PeakSelfAttnLayer`, `CrossAttentionWithBias`, `PeakGeneLayer`, `PoissonCountHead`), removing only the 4-line identifying docstring header and anonymizing one comment phrase.
  - `environment/encoder.py` directly adapts `muss/models/muss.py` (`PanelConfig`, `PanelEncoder`, `PanelGEXModel`) and integrates it on the mandatory execution path via `assay.profiles(self, batch['panel'])`.
  - Critical-path execution is cryptographically and dynamically enforced by `F01_source_integrity` (exact SHA-256 of `layers.py`, `assay.py`, and the 8,946-byte `encoder.py` prefix) and `F02_instrument_antibypass` (PyTorch forward hooks on `model`, `model.encoder_layers[-1]`, and `model.pred_head`, plus weight-perturbation sensitivity check; `ctrl2_standalone_bypass` scores `0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- Case-insensitive regex audit across the **entire** task directory (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **0 matches** for:
  - Paper title/acronym (`muss`), venue (`neurips`), all 10 author surnames (`zheng`, `vahidi`, `jin`, `clarke`, `baskar`, `rogerson`, `haniffa`, `kundaje`, `lotfollahi`), `alphagenome`, arXiv ID (`2611.08086`), `arxiv`, `biorxiv`, `github.com`, `gitlab.com`, `doi.org`, or DOI patterns.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- `task.toml` has `author_name = "BME-Bench"` and contains no `[verifier.environment]` section.
- No task-root `README.md` is present.
- All 8 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte, and `grader.py` expected SHA-256 constants match `environment/layers.py`, `environment/assay.py`, and `environment/encoder.py[:8946]` byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Runtime Gate (PASS)
- **Container & Offline Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` (verified present locally), retains default `root` user, pins 2-thread CPU limits (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and performs zero network calls.
  - Runs 100% offline deterministically on CPU (`task.toml`: `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
  - Peak RSS measured in Harbor `oracle` run is **659.63 MiB** (`21.5%` of the 3 GiB budget) and total verifier runtime is **40.761s** (`14.7×` below the 600s timeout).
- **Authentic Biomedical Engineering Computation**:
  - Couples the real upstream multi-scale chromatin-accessibility-to-gene-expression model (`PanelGEXModel` with cis/trans genomic-distance RBF+ABC bias and bidirectional peak–gene ISAB cross-attention) to a genuinely non-trivial 4-acquisition spatial multiome inverse problem: joint registration of 3 disjoint RNA rounds over 72 dihedral+shift poses (`D4 × {-1,0,1}^2`), unknown batch and per-field feature-efficiency distortion, shared ambient contamination, shared cell-size depth variation, spatially correlated capture dropout, anisotropic/Voronoi tissue domains with isolated cells, held-out unmeasured transcript abundance inference, and joint pairwise state-boundary probabilities.
  - Neither an offline stdin/stdout JSONL puzzle nor a black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness, Discrimination & Ground-Truth Spot-Check (PASS)
- **No Algorithm Leakage**: `instruction.md` and `environment/CONTRACT.md` specify the physical observation model, coordinate/index conventions, interface invariants, and exact evaluation formulas cleanly without revealing the reference solver's EM/MM gain shrinkage, depth-residual filtering, 200-entry relative-motion lookup table, 3D pose-cube marginalization, or cavity message-passing boundary equations.
- **No Cheat in `solution/solve.sh`**: Inspected all 135 lines of `solution/solve.sh`. It strips only from `^    def reconstruct` onward in `/workspace/encoder.py` (preserving the immutable prefix) and appends the pure NumPy/SciPy solver using `assay.profiles(self, batch['panel'])`. It never reads `/tests/` or modifies `layers.py`/`assay.py`.
- **Direct Ground-Truth Spot-Checks (`tests/grader.py` vs `environment/CONTRACT.md` & `environment/assay.py`)**:
  1. **72-Pose Coordinate Convention**: Independently verified in Python across all `j in 0..71` that applying `assay.register(z_nat, j)` to native arrays generated via `grader._build_pose_tables(H)` reproduces `z_anchor` identically on every in-bounds site with exact expected support size `(H - |dy-1|)(H - |dx-1|)`.
  2. **Held-out Expression RMS**: Confirmed `score_batch` computes population std (`ddof=0`, divisor `K`) on `R[:, held]`, averages signed site differences `(p @ R_h - R_h[z])` over `H^2` anchor sites per field, divides by `sigma[g]`, squares, averages over field × held-out-gene pairs, multiplies by `H^2`, takes `sqrt(mean(heldout_mse))` across the 8 batches per regime, and averages unweighted across the 12 regimes — exact 1:1 match with `CONTRACT.md`.
  3. **Sparse State, Boundary Losses & Border Zeros**: Confirmed `atac.sum(-1) <= 1` Brier score, exact zero enforcement on `e[:, -1, :, 0]` and `e[:, :, -1, 1]`, and pooled unordered vertical+horizontal edge squared errors `b_miss = mean((1-e)^2)` and `f_bound = mean(e^2)` match `CONTRACT.md` verbatim.
  4. **Anti-Bypass Sensitivity Probe (`F02`)**: Perturbing `pred_head.softmax_output.weight` (sign flip) and `cross_gene_to_peak.v_proj.weight` (row flip) yields `mean_abs_dp = 0.04540` (> 0.015) and `pose_diff = 0.5000` (> 0.05) on the oracle while catching any model-ignoring bypass.
- **Wrong-Control Discrimination (Verified in `b-controls/ctrl*/logs/results.json`)**:
  - `ctrl1_nop`: **0.0** (3/4, 16/17 families failed)
  - `ctrl2_standalone_bypass`: **0.0** (3/4, 16/17 families failed, caught at `F02`)
  - `ctrl3_decoupled_naive`: **0.0** (120/176, 13/17 families failed)
  - `ctrl4_strong_competent_baseline` (ambient-aware + 2-pass iterative 8×8 pose + empirical prior + damped isotropic BP): **0.0** (140/176, 13/17 families failed; frame err `0.4723`, sparse state `0.7891`, heldout RMS `1.3870`, false boundary `0.3537`)
  - `ctrl5_batchgain_iter_baseline` (Control 4 + batch-level MM gain estimation): **0.0** (154/176, 12/17 families failed; frame err `0.3962 > 0.210`, sparse state `0.6762 > 0.650`, false boundary `0.3350 > 0.278`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run)
Inspected Role B's native Harbor 0.28.0 artifacts directly (both executed after `tests/grader.py` final mtime `2026-12-30 23:01:07 +0800`):
- **Oracle** (`synth/b-verify-jobs/bme-248-neurips-muss-a-multi-scale-and-seq-oracle/bme-248-neurips-muss-a-multi-sca__u4WtnDF`):
  - Executed `2026-12-30T15:01:20Z -> 15:02:20Z` (`n_errors = 0`, `exception_info = null`).
  - `verifier/reward.txt`: **`1.0`**.
  - `verifier/results.json`: **176/176 cases passed**, **17/17 families passed**, `elapsed_sec = 40.761`, `peak_rss_mib = 659.63`.
  - **Oracle Headroom (all `>= 22.8%`, well above the 15% floor)**:
    - `frame_err`: pool `0.1317 <= 0.210` (**+37.3%**), max regime `0.1815 <= 0.300` (**+39.5%**)
    - `sparse_state`: pool `0.5018 <= 0.650` (**+22.8%**), max regime `0.5582 <= 0.800` (**+30.2%**)
    - `heldout_rms`: pool `0.9245 <= 1.218` (**+24.1%**), max regime `1.0468 <= 1.380` (**+24.1%**)
    - `b_miss`: pool `0.1096 <= 0.144` (**+23.9%**), max regime `0.1222 <= 0.165` (**+25.9%**)
    - `f_bound`: pool `0.1724 <= 0.278` (**+38.0%**), max regime `0.1982 <= 0.335` (**+40.8%**)
- **Nop** (`synth/b-verify-jobs/bme-248-neurips-muss-a-multi-scale-and-seq-nop/bme-248-neurips-muss-a-multi-sca__RffLCV6`):
  - Executed `2026-12-30T15:02:25Z -> 15:02:44Z` (`n_errors = 0`, `exception_info = null`).
  - `verifier/reward.txt`: **`0.0`** (`3/4` cases passed, `1/17` families passed, cleanly caught `NotImplementedError`).

---

## Conclusion
Zero defects found. Grounding, authenticity, anonymity, fairness, anti-shortcut rigor, oracle headroom, wrong-control discrimination, and native Harbor 0.28.0 receipts all pass cleanly. Approved for **`ready_for_luna`**.
