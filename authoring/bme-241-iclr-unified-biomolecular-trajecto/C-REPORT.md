# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 2)

**Task ID**: `bme-241-iclr-unified-biomolecular-trajecto`  
**Theme / Stack**: `T05_CSB` / `compbio-gpu` (`cpus=2`, `memory_mb=4096`, `gpus=0`, `verifier.timeout_sec=600.0`)  
**Verdict**: **`ready_for_luna`**  
**Audit Score**: **96 / 100** (0 defects)

---

## 1. Strict 2025–2026 Full-Text Paper + Official Repo Grounding Check — PASS
- **Publication Year & Full-Text Assets**:
  - `seed_spec.json` confirms `pub_year = 2026` (ICLR 2026, arXiv `2602.07588v2`).
  - `authoring/bme-241-iclr-unified-biomolecular-trajecto/paper.pdf` exists (`8,911,864` bytes, valid `%PDF-` header).
  - `authoring/bme-241-iclr-unified-biomolecular-trajecto/paper.txt` exists (`89,429` chars, well above the `14,000`-char minimum).
  - `authoring/bme-241-iclr-unified-biomolecular-trajecto/upstream-repo/` exists with verified `git rev-parse HEAD == c08e5e3cd49d45c6d748387e78224843bd356f50` matching `seed_spec.json`.
  - `PROVENANCE.md` accurately maps Paper Sections/Equations/Appendices (`§3.1–§3.3`, `Eq 1–12`, `§4.1–§4.2`, `Appendices B/C/E/F/G`, `Algorithm 1`) to exact upstream repo files (`module/interpolant_matcher.py`, `utils/geometry.py`, `module/model.py`, `eval_prot.py`, `module/graph.py`, `module/torchmd_et.py`) and transparently scopes the Round 1 and Round 2 synthetic acquisition/switching benchmark extensions.
- **Substantive Critical-Path Upstream Code Integration**:
  - `environment/interpolant_matcher.py` preserves the exact 4,037-byte upstream `StochasticInterpolantMatcher` prefix (all 15 upstream methods verbatim from `module/interpolant_matcher.py` up to `sample_conditional_flow`, SHA-256 `bc6cecacf25d2612ba17bc616a4038637e061f3bc8380245c500898f7db97db7`), followed by the editable `recover` slot and `INTERP_MATCHER = StochasticInterpolantMatcher()`.
  - `environment/geometry.py` embeds upstream `kabsch_numpy` verbatim from `utils/geometry.py` (SHA-256 `695534bee39978d300d2c82f2f8e60b52055e2d8a7c039bcff8f0a8c8a239a6e`).
  - `tests/hidden_eval.py` enforces byte-for-byte SHA-256 locks on `decoder.py`, `geometry.py`, and the 4,037-byte prefix of `interpolant_matcher.py`, plus AST method-order checks and pre-/post-run runtime singleton checks. `standalone_bypass` fails immediately (`0.0`, `0/1`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — PASS
- Case-insensitive regex audit across the entire `tasks/bme-241-iclr-unified-biomolecular-trajecto/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **0 provenance or identity leaks**:
  - Zero occurrences of paper title, authors, venue (`ICLR`), arXiv/bioRxiv/DOI/GitHub/GitLab URLs, or upstream model/dataset identifiers (`pvb`, `dyVAE`, `dyAdjMatch`, `torchmd`, `mdCATH`, `MISATO`, `PDBBind`). *(Note: `solution/method.py` contains a local helper named `def atlas(ref, bank)` referring to a differential-geometry chart; it is neither agent-visible nor a provenance reference.)*
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `task.toml` has `author_name = "BME-Bench"` and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS
- **Authentic Biophysical Inverse Problem**: Models a four-chain rigid α-helix bundle (`52` Cα sites, `13` per chain) undergoing 3-DOF collective conformational dynamics (inertia, damping, piecewise stiffness, equilibrium shifts), reversible single-helix and concerted opposite-sign screw switches (`2.15–3.40 Å` axial slide + `0.11–0.175 rad/Å` right-handed axial spin), counterfeit persistent screw registration faults (`6–13` records), isolated chain shifts, independent block-piecewise detector distortions `H` and `(D, h)`, stochastic interpolant bridge acquisition (`y0`, `yt`), sparse outliers up to `13 Å`, and consecutive whole-chain occlusions (`6–16` records). Strictly NOT a toy stdin/stdout puzzle or black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread `OPENBLAS`/`OMP`/`MKL`/`TORCH` caps and `PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline deterministically on 2 CPU cores (`gpus = 0`, `memory_mb = 4096`), with observed peak RSS **`553.67 MiB`** (`<= 3072 MiB` / `3 GiB`).
  - `tests/test.sh` and `solution/solve.sh` are executable, clean, and `solution/solve.sh` / `solution/method.py` never read `/tests/` or cheat.

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination — PASS
- **Anti-Shortcut & No Recipe Leakage**: `CONTRACT.md` defines the exact generative acquisition equations, physical invariants, interface, and scoring metrics without prescribing or leaking closed-form algorithmic recipes (no mention of quadratic chart lifts, banded temporal solvers, Viterbi DP penalties, consensus leave-one-chain pose estimation, or changepoint segmentation penalties). The coupled discrete switching + counterfeit screw registration + non-aligned block calibration inverse problem is neither self-fuzzable nor convex KKT self-certifiable.
- **100% Fairness**: Every tested constraint (`<= 10000 Å`, steric `>= 3.0 Å`, intra-chain consecutive bond `<= 4.19 Å`, rigid-chain SVD `<= 1e-5 Å`), coordinate/rotation convention (`xR + b`, right-handed), Kabsch float32-to-float64 alignment convention, fast/quiet lag-2 tie-breaking rule, `< 10.0 Å` inter-chain contact union, transverse gap error, and all 5 pooled + 30 per-regime ceilings match `CONTRACT.md` verbatim.
- **Oracle Headroom**:
  - Pooled headrooms (`100 × (ceiling - value) / ceiling`): `obs_frame +23.22%`, `fast_motion +20.83%`, `quiet_motion +17.80%`, `contact_dist +20.24%`, `chain_gaps +20.84%`.
  - All 30 regime × metric cells strictly `>= 15%` (min `+15.39%` at `R3/fast_motion`, max `+32.43%` at `R0/obs_frame`).
- **Wrong-Control Discrimination (Verified in `b-controls/r2/results/summary.json`)**:
  - `nop`: `0.0` (`4/10`)
  - `standalone_bypass`: `0.0` (`0/1`, static AST/prefix rejection)
  - `decoupled_static`: `0.0` (`198/233`, fails `6/6` regimes)
  - `r1_winner` (archived Round 1 solver): `0.0` (`198/233`, fails `6/6` regimes, pooled `obs_frame=2.715`, `fast_motion=1.249`)
  - `a_strong_competent_baseline` (21-state HMM without within-record contrast): `0.0` (`214/233`, fails `6/6` regimes, pooled `fast_motion=0.3951 > 0.323`, `quiet_motion=0.2001 > 0.185`, `contact_dist=0.2618 > 0.244`)
  - `b_independent_strong_baseline` (block `H/(D,h)` + 3-DOF PCA + Tikhonov + residual switch detector): `0.0` (`198/233`, fails `6/6` regimes, pooled `obs_frame=0.6647`, `fast_motion=1.1340`)

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks — PASS
- **Timestamp Consistency**: Latest task file modification in `tasks/bme-241-iclr-unified-biomolecular-trajecto/` is `2026-12-31T07:07:57Z` (`tests/hidden_sim.py`), strictly preceding both Harbor verification runs.
- **Oracle Receipt** (`synth/b-verify-jobs/bme-241-iclr-unified-biomolecular-trajecto-oracle/bme-241-iclr-unified-biomolecula__beqG6KF`, `07:13:42Z–07:14:50Z`):
  - `verifier/reward.txt == 1.0`, `result.json` `exception_info == null`.
  - `verifier/results.json`: `233/233` passed (`integrity 3/3`, `interface_smoke 1/1`, `R0..R5 192/192`, `regime_slas 30/30`, `pooled_slas 5/5`, `determinism_and_resources 2/2`).
  - `elapsed_sec = 35.62 s` (`16.8×` margin under `600 s`), `peak_rss_mib = 553.67 MiB`, determinism repeat `max_dv = 0.0`, `max_dden = 0.0`.
- **Nop Receipt** (`synth/b-verify-jobs/bme-241-iclr-unified-biomolecular-trajecto-nop/bme-241-iclr-unified-biomolecula__kzNTzUX`, `07:14:59Z–07:15:18Z`):
  - `verifier/reward.txt == 0.0`, `result.json` `exception_info == null`, `4/10` passed, `elapsed_sec = 1.37 s`.
- **Independent Mathematical Ground-Truth Spot-Checks** (executed directly in `bmebench-base-compbio-gpu:arm64` with `--network none`):
  1. **Rotation Handedness (`rodrigues_row`, `rodrigues_row_batch`)**: Matches right-handed row-vector rotation `scipy.spatial.transform.Rotation.from_rotvec(rv).as_matrix().T` to `atol=1e-12`.
  2. **Simulator Invariants & Ground-Truth Geometry**: Across 18 sampled cases spanning all 6 regimes (`c_idx in {0, 15, 31}`), every case satisfies `t in (0.09, 0.91)`, `sigma <= 1.0`, zeroed masked entries, at most 1 full missing chain per record, gap lengths in `[6, 16]`, `>= 9` sites on non-gap chains, ground truth `G` passes `check_geometry(G, ref)` (`>= 3.0 Å` steric, `<= 4.19 Å` bond, `<= 1e-5 Å` rigid chain), and self-scoring `G` returns exact `0.0` on all 5 metrics.
  3. **Operator Consistency**: `hidden_eval.indep_expectation_on_den` and `hidden_eval.indep_drift` match `INTERP_MATCHER` and the bridge endpoint identity `yt + (1 - t) * drift == y0 + v` to `atol=1e-12`.

---

## Final Decision
Zero defects found across grounding, anonymity, real-systems authenticity, fairness, baseline discrimination, Harbor receipts, and mathematical spot-checks. Approved as **`ready_for_luna`** (`score = 96`).
