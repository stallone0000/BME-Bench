# Role C Independent Engineering, Real-Systems & Anonymity Audit Report — `bme-300-isbi-xlstm-hved-cross-modal-brain`

- **Task ID**: `bme-300-isbi-xlstm-hved-cross-modal-brain`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu`
- **Audit Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification (PASS)
- **Seed metadata (`seed_spec.json`)**: `pub_year = 2025`, `venue = "ISBI"`, `title = "XLSTM-HVED: Cross-Modal Brain Tumor Segmentation and MRI Reconstruction Method Using Vision XLSTM and Heteromodal Variational Encoder-Decoder"`, `repo_url = "https://github.com/quanato607/xlstm-hved"`, `head_sha = "c1e1542b31842ef6a8934837d9b7c12dc580bae1"`.
- **Full-text artifacts on disk**:
  - `paper.pdf`: valid PDF 1.7 document (`594,589` bytes, 5 pages).
  - `paper.txt`: `19,070` characters (`19,417` bytes, well above the `>= 14,000` char requirement).
- **Upstream repo & SHA verification**:
  - `upstream-repo/` exists on disk with `git rev-parse HEAD == c1e1542b31842ef6a8934837d9b7c12dc580bae1` (exact match).
- **Provenance & AST-level critical-path integration**:
  - `PROVENANCE.md` maps Paper §1, §2.1 (Fig. 1), §2.2, §2.3 (Fig. 2 left), §2.4 (Fig. 2 right), §3.1–3.3 (Tables 1–2), and §5 directly to `RA_HVED.py`, `buildingblocks.py`, `UxLSTM/nnunetv2/nets/vil_layer.py`, `UxLSTM/nnunetv2/nets/vision_lstm.py`, `modules/DuSFE.py`, `BraTSdataset.py`, `evaluation.py`, and `metrics.py`, with a clear sanitized extraction crosswalk.
  - Independently executed `python3 authoring/.../verify-source.py`: confirmed **identical executable ASTs** for all three upstream operators on the critical execution path of `environment/engine.py:infer`:
    1. `buildingblocks.py:ProductOfExperts.forward` → `environment/fusion.py:GaussianBank.forward`
    2. `UxLSTM/nnunetv2/nets/vision_lstm.py:parallel_stabilized_simple` → `environment/memory.py:retrieve` (invoked 3× per exam along z, y, x bidirectional lines in `engine.spatial`)
    3. `modules/DuSFE.py:DuSEAttention.forward` → `environment/branches.py:PairedGate.forward`
  - Role B confirmed `ctrl2_bypass` (monkey-patching `PairedGate.forward`) scores `0.0` (caught by runtime operator instrumentation + frozen SHA-256 / AST checks).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Audited all 17 files under `tasks/bme-300-isbi-xlstm-hved-cross-modal-brain/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) via case-insensitive regex scan for paper title tokens, all 11 author names, venue (`ISBI`), `arXiv`/`bioRxiv`/DOIs, GitHub/GitLab URLs, upstream class/module names (`XLSTM`, `HVED`, `DuSFE`, `DuSEAttention`, `ProductOfExperts`, `BraTS`, `MatrixLSTM`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches (100% clean)**.
- Confirmed `task.toml` specifies `author_name = "BME-Bench"`, `category = "T03_MIC"`, `difficulty = "hard"`, and contains no `[verifier.environment]` block. No task-root `README.md` exists.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)
- **Container & runtime hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, retains default `root` user, caps BLAS/OMP/MKL/PyTorch threads to 2 with `OMP_WAIT_POLICY=PASSIVE` and `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096` in `task.toml`; peak RSS `565.53 MiB <= 3072 MiB`).
- **Authentic BME physics & computation**: Genuine 3D postoperative brain MRI inverse problem combining multi-contrast quadratic log-receive bias field estimation (with mixed second-order terms and ±0.45 saturation), wrapped phase-encoding `y`-ghost unmixing (single-sided, symmetric two-sided, and half-period Nyquist copies), spatially modulated Rician magnitude noise estimation & debiasing, upstream Product-of-Experts multi-modal evidence fusion, 3-axis bidirectional parallel mLSTM spatial context retrieval, forward-PSF-coupled 3D tissue deconvolution & partial-volume synthesis, and upstream paired scSE/csSE cross-branch readout across all 15 nonempty contrast subsets. Not a toy JSONL puzzle and not a black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **Anti-shortcut & no recipe leakage**: `CONTRACT.md` defines only the physical forward model, acquisition conventions, frozen operator interface, hard invariants, and evaluation metrics/ceilings — zero closed-form inverse solver recipes are leaked.
- **Oracle hygiene (`solution/`)**: Inspected `solve.sh`, `calibration.py`, `tissue.py`, and `sweep.c`. Zero references to `/tests`, `/logs`, or verifier internals; clean C-accelerated mean-field deconvolution + peripheral-weighted bias/deghost calibration.
- **Wrong-control discrimination (`B-REPORT.md`)**:
  - `ctrl1_nop` (untouched starter): `reward = 0.0` (`11/48`)
  - `ctrl2_bypass` (monkey-patched `PairedGate.forward`): `reward = 0.0` (`12/48`, bypass caught)
  - `ctrl3_decoupled` (scalar gain + convex blend): `reward = 0.0` (`13/48`)
  - `ctrl4_strong_baseline` (competent baseline: 2-step IRLS quadratic bias + exact 1/2-sided FFT de-ghosting + Rician debiasing + local `sd` + 3D Potts MRF + PSF-blurred synthesis): `reward = 0.0` (`26/48` — passes integrity/interface/resource and `13/22` multi-contrast checks, yet fails 6/8 hidden families including all 4 single-contrast regimes, multi-contrast subsets, and `5/5` pooled SLAs by `1.6×–5.7×`).
- **Fairness & headroom**: All 10 continuous SLAs exhibit **+21.8% to +28.5%** oracle headroom (`>= 15%` required) with `0/596` hard failures and zero host-load microbenchmarks.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)
Verified timestamps confirm both Harbor jobs completed **after** the final modification to `tasks/bme-300-isbi-xlstm-hved-cross-modal-brain/` (`19:45:30` vs oracle `19:47:59` and nop `19:49:34`):
- **Oracle (`bme-300-isbi-xlstm-hved-cross-mo__3BMRfrv`)**:
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `n_errored_trials: 0`.
  - `verifier/results.json`: `48/48` passed across all 8 families, `596/596` exams evaluated, `0` hard failures, `main = 105.98 s <= 540 s`, `total = 122.45 s <= 560 s`, `peak_rss = 565.53 MiB <= 3072 MiB`.
  - Pooled metrics vs ceilings: WT `0.014829 <= 0.01935` (+23.4%), TC `0.063155 <= 0.08835` (+28.5%), ET `0.084615 <= 0.1144` (+26.0%), Comp RMSE `0.021421 <= 0.0281` (+23.8%), Grad RMSE `0.014222 <= 0.0184` (+22.7%).
  - Worst-regime means vs ceilings: WT (`t1c`) `0.064682 <= 0.0827` (+21.8%), TC (`t2`) `0.203304 <= 0.27` (+24.7%), ET (`t1`) `0.304352 <= 0.411` (+25.9%), Comp (`t1`) `0.043032 <= 0.057` (+24.5%), Grad (`t1`) `0.023194 <= 0.0301` (+22.9%).
- **Nop (`bme-300-isbi-xlstm-hved-cross-mo__8Vj8byu`)**:
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `n_errored_trials: 0`.
  - `verifier/results.json`: `11/48` passed, `37/48` failed (`static_ok: false`, `519/596` hard failures, pooled WT `0.468268`, TC `0.751905`, ET `0.785759`, Comp `0.111815`, Grad `0.067536`).

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Frozen SHA-256 & `# Extension` prefix byte offsets (`grade.py` vs `environment/`)**: Independently recomputed SHA-256 digests of `engine.py` (`8f34cb46...`), `memory.py` (`9cb71c16...`), `fusion.py[:619]` (`38cf36f7...`), and `branches.py[:2614]` (`f6fba9ee...`); exact byte match with `grade.py`, and byte indices `619` and `2614` land cleanly on the newline ending `# Extension`. `tests/test.sh` is executable (`0o755`).
2. **PSF discretization & half-sample reflection (`synth_exams.py:45-61` vs `CONTRACT.md`)**: `radius = floor(4*psf + 0.5)`, normalized 1D Gaussian applied separably with `scipy.ndimage.convolve1d(..., mode="reflect")` (half-sample symmetric reflection repeating edge voxels) — exact match.
3. **Wrapped phase-encode `y`-ghosting (`synth_exams.py:322-345` vs `CONTRACT.md`)**: `np.roll(mag, shift=d, axis=1)` maps input `(y - d) mod Y` to output `y`; single-sided, symmetric two-sided, and single-counted Nyquist half-period shifts all keep total `|weight| < 0.22` — exact match.
4. **Completion RMSE & Gradient RMSE (`synth_exams.py:534-553` vs `CONTRACT.md`)**: Evaluated in `float64` from `float32` predictions against `float64` clean targets; Completion RMSE averages over absent channels (or all 4 when none absent) × `R = (labels_true != 0)`; Gradient RMSE averages `(e(w) - e(v))^2` over all 4 channels and all directed positive-unit edges from `v in R` to in-bounds neighbor `w` along `z, y, x` without padding — exact match.
