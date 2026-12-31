# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-217-neurips-brainomni-a-brain-foundati` (Round 2)

## Verdict: `ready_for_luna` (Score: **97 / 100**, Defects: **0**)

Task `bme-217-neurips-brainomni-a-brain-foundati` (Round 2, theme `T01_BSP`, stack `neuro-signal`) passes all mandatory full-text 2025–2026 paper/repo grounding, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut/fairness, Round-1-winner failure, and native Harbor 0.28.0 receipt verification gates with **zero defects**.

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| `pub_year in (2025, 2026)` | `seed_spec.json` records `pub_year: 2025` (NeurIPS 2025, arXiv `2505.18185v3`) | PASS |
| Full-text `paper.pdf` & `paper.txt` on disk | `paper.pdf` resolves to a valid PDF 1.7 document (`3,027,345` bytes, 18 pages); `paper.txt` is `88,915` chars (`>= 14,000` chars) | PASS |
| `PROVENANCE.md` section-to-repo mapping | Explicitly maps §2.1, §3.1, Appendix E Alg. 1, §2.2 Fig. 1, Appendix B.1/B.2/G, §2.2 Eq. 4 / Appendix K Table 10, §2.2 Eqs. 1–5 / §4.2 Table 4, and §2.3 to `factory/utils.py`, `model_utils/module.py`, `model_utils/vq.py`, `model_utils/loss.py`, `braintokenizer/model.py`, `braintokenizer/metrics.py`, and `brainomni/model.py`, plus explicit Round 1 and Round 2 engineering extension notes | PASS |
| Official `upstream-repo/` & exact `head_sha` | `git -C upstream-repo rev-parse HEAD` = `340d6b5aba886af76b217272cdb3251651e9bf16`, exact match to `seed_spec.json` (`https://github.com/opentslab/brainomni`) | PASS |
| Substantive source-code integration on critical path | `environment/spatial.py` retains upstream `ForwardSolution` and `BackWardSolution` verbatim from `model_utils/module.py` and executes `ForwardSolution` inside `device.field(query, gain)` on every recording; `environment/codec.py` retains upstream `EuclideanCodebook` and `RVQ.encode` from `model_utils/vq.py` and executes `RVQ.decode` inside `tests/grade.py` for both the full-archive (`Q`) and mandatory-prefix backup (`Q0`) paths; `environment/losses.py` retains upstream `get_pcc`, `compute_l1_loss`, `get_time_loss`, and `get_frequency_domain_loss` from `model_utils/loss.py`. Role B proved standalone bypass (`r2_c2a_standalone_bypass`, `7/102`) and frozen-module tampering (`r2_c2b_tamper_frozen`, `5/12`) both fail `0.0` | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)

- **Agent-visible & task-wide provenance scan** (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`): Case-insensitive grep across the entire `tasks/bme-217-neurips-brainomni-a-brain-foundati/` tree for paper title (`brainomni`, `foundation model`), all author names/surnames (`qinfan`, `ziyun`, `xiao`, `cui`, `zhang`, `chen`, `wu`, `thwaites`, `woolgar`, `zhou`), venue (`neurips`), arXiv/bioRxiv/DOI (`2505.18185`, `arxiv`, `biorxiv`, `doi.org`, `10.[0-9]{4}/`), upstream module/dataset names (`braintokenizer`, `sensortype`, `synamps`, `neuroimaging`), and URLs (`http://`, `https://`, `github`, `gitlab`) returned **0 leaks**. Only the two required institutional MIT copyright notices (`Copyright (c) 2025 OpenTSLab` and `Copyright (c) Meta Platforms, Inc. and affiliates.`) remain in `environment/LICENSE`, with zero paper title, author names, venue, IDs, or URLs.
- **Local environment & mirror leak scan**: Case-insensitive grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `huggingface`) returned **0 matches**.
- **Public handoff integrity**: All 11 public files match their SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authorized container & runtime hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user (the verifier drops privileges to `nobody` for untrusted candidate execution), caps CPU threads to 2 (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), preserves pristine reference copies in `/opt/array/`, runs 100% offline deterministically on CPU (`gpus = 0`), and peaks at `555.89 MiB` worker RSS (`<= 3072 MiB` / `<= 3 GiB`).
- **Authentic biomedical signal-processing physics**: Solves a coupled 64-sensor mixed EEG (scalp potential, head-fixed `jac = 0`) + MEG (axial gradiometer + magnetometer, helmet-fixed with analytical Biot-Savart 3D displacement Jacobians `jac`) spherical-head dipole inverse and dual-receiver rate-constrained 4-stage binary-sign RVQ telemetry problem over 16 cortical dipole sources (`T = 512` at `256 Hz`), incorporating:
  - Block-wise AR(1) 3D head movement `d` clipped to `[-0.10, 0.10]` helmet radii;
  - Per-channel FIR sensor memory `(1 - tap) V[t] + tap V[max(0, t - lag)]` evaluated on the true displaced field across erasures, movement, and switches;
  - 2–3 unlogged simultaneous front-end range switches redrawing connected-lead-centered signal gains `g`, reference couplings `a`, and uncentered ocular/muscle monitor couplings `w` to unit-RMS `aux` traces;
  - Per-sample drifting + broadband per-modality common references `r`, 16 completely absent sensors `H`, 16-sample block erasures and contact-impedance fault bursts (`< 50%` of delivered blocks), and orthonormal DCT-II neural PSD priors;
  - One byte-budgeted (`1024..1536` optional bytes) 4-stage RVQ packet stream decoded by both the full archive (`P`, `F(P)`, `D(P)` over a half-second 128-sample window) and a mandatory-prefix-only backup monitor (`D0(P0)` over the full 2 seconds).
  - Clearly NOT an offline JSONL puzzle and NOT a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **No algorithm recipe leak**: `instruction.md` and `environment/CONTRACT.md` specify the physical measurement model, conventions, hard limits, and evaluation formulas completely and unambiguously without leaking solver recipes (no mention of high-pass change-point DP, variable-projection Gauss-Newton/PCG, Bayesian block-variance mixtures, multiple-choice knapsack, spectral magnitude projection, or dual-path Cholesky lattice beam search).
- **Non-cheating oracle**: `solution/solve.sh` only splices `solution/spatial.inc` and `solution/codec.inc` into the `# BEGIN EDIT` / `# END EDIT` regions of `/workspace/spatial.py` and `/workspace/codec.py`. Both `.inc` files implement pure numerical inverse modeling and dual-receiver rate-distortion encoding with zero `/tests/` reads or hardcoded test knowledge.
- **Role B wrong-control & Round-1-winner discrimination (`b-controls/r2_controls_summary.json`)**: All **8/8** wrong controls fail with `reward = 0.0`:
  - `r2_c1_nop`: `0.0` (`27/42`, early-rejected after `slip`: `rec_rms = 1.0986`)
  - `r2_c2a_standalone_bypass`: `0.0` (`7/102`, blocked by isolated read-only `/opt/array` worker staging)
  - `r2_c2b_tamper_frozen`: `0.0` (`5/12`, blocked at `integrity_and_contract`)
  - `r2_c3_decoupled_static`: `0.0` (`27/42`, fails all 5 axes on `slip`, early-rejected)
  - `r2_c4a_strong_ind_baseline` (Role B independent IRLS + memory + displacement + dual-receiver RVQ without exact switch detection): `0.0` (`44/62`, fails `slip` & `ocular`, early-rejected)
  - `r2_c4b_archived_strong_baseline` (14-pass alternating inverse + 10-sweep dual-receiver coordinate encoder): `0.0` (`67/82`, fails `rec_rms` across all 3 completed regimes `slip=0.1071`, `ocular=0.1117`, `burst=0.1738` before early-reject)
  - `r2_c5_archived_r1_winner` (**Round 1 winning `gpt-6.2-sol medium` strategy**): `0.0` (`27/42`, fails all 5 axes on `slip`: `rec_rms=0.4856`, `mae_p=0.3670`, `mae_f=0.1489`, `mae_d=0.3069`, `mae_d0=0.4687`; early-rejected)
  - `r2_c6_full_stream_only` (oracle inverse + archive-only RVQ ignoring backup monitor): `0.0` (`71/82`, fails `mae_d0` across all 3 completed regimes `0.3544..0.3608 > 0.271` before early-reject)

### Ground-Truth Spot-Check (`tests/generator.py`, `tests/grade.py`, `tests/worker_runner.py` vs `environment/CONTRACT.md`)

1. **Physical forward model & invariants (`tests/generator.py`)**:
   - Verified `encode_leadfield` encodes `(query, gain)` and asserts `max(|device.field(query, gain) - L|) <= 1e-12`; verified `jac[:, kind == 0, :] == 0.0`, Biot-Savart analytical displacement derivatives on axial gradiometers (`r=1.00, 1.25`) and magnetometers (`r=1.00`), and clean full-array within-type mean referencing.
   - Verified exact acquisition equations `V`, `M` (using `max(0, t - lag[c])` on displaced `V` prior to erasures/switches), and `x` (`g*M + a*r + w_aux*aux + noise`), connected-lead-centered `g`/`a` (`b_g in [0.20, 0.31]`, `b_a in [0.08, 0.20]`), AR(1) clipped `d` (`rho in [0.50, 0.96]`, `disp_scale in [0.032, 0.060]`), unit-RMS passband + Gaussian transient `aux` (`1–12` & `1–45 Hz`), orthonormal DCT-II `J` (`psd.sum(axis=1) == 512`), strictly `< 50%` delivered-block faults, `>= 2` delivered sensors per kind per block, `len(H) == 16`, 4 disjoint same-kind absent pairs, and `verify_recording_invariants` assertions on every generated recording.
2. **Metrics, dtypes, early rejection & thresholds (`tests/grade.py`)**:
   - Verified stacked recovery RMS (`np.vstack([z - J, L[H, :] @ (z - J)])`, 32×512), CPU `int64` `RVQ.decode` promoted from `float32` to `float64` for both `Q` and prefix-only `Q0`, `F` using `torch.hamming_window(512, periodic=True, dtype=torch.float32).to(torch.float64)` + `torch.fft.rfft(..., n=512, dim=-1, norm="ortho")` across all 257 bins, normalized differential traces `D(P)` (128 samples from `start`, 512 entries) and `D0(P0)` (512 samples, 2048 entries), equality-passing comparisons (`<=`), and exact verbatim agreement of all 5 `POOLED_LIMITS` and 20 `REGIME_LIMITS` with `CONTRACT.md`.
   - Verified contract-compliant early rejection (`sum(completed_means) / 4.0 > plim`), and boundary-only hard-limit checks (`boundary_zero_minbudget`, `boundary_extreme_maxstart`, `boundary_sparse_outage`).
3. **Isolation, purity, AST & repeatability (`tests/grade.py` + `tests/worker_runner.py`)**:
   - Verified byte-identity checks for frozen `device.py`, `losses.py`, `run.py`, `smoke.py` and outer templates of `spatial.py`/`codec.py`, UTF-8/LF enforcement, single-marker enforcement, exact AST check of `def recover(self, p):` and `def pack(self, p, z):` (4-space indent, no decorators/defaults/extra defs), unprivileged `nobody` execution in `0555` empty `cwd` with `0444`/`0555` read-only staged modules and pipe-FD IPC, empty `stdout`/`stderr`, input dict `p`/`L` and `z` immutability, `30 s` per-call timeout (including startup on call 1), `3072 MiB` RSS cap, and post-batch + fresh-process repeatability (`np.array_equal(words)`, `|dz| <= 1e-11 + 1e-11|z|`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

Both Harbor receipts share identical `task_checksum` (`5b6d213b2f447670c9df552d30fcb74a240a6b97a122216eb23596f9efca868e`) and post-date all task files (latest task mtime `2026-12-31 16:30:58`; oracle ran `16:35:22–16:36:02`, nop ran `16:36:10–16:36:28`):

- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-oracle/bme-217-neurips-brainomni-a-brai__YEsqiPT`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `102/102` pass (`0` fail) across all 7 families, `total_verify_sec: 24.553` (`24.4×` margin under `600 s`), `max_call_sec: 1.208` (`<= 30.0 s`), `max_rss_mib: 555.89` (`<= 3072 MiB`)
  - Fair oracle headroom (all 25 axes `>= 15%`):
    - Pooled: `rec_rms = 0.068386 <= 0.082` (**+16.60%**), `mae_p = 0.170120 <= 0.210` (**+18.99%**), `mae_f = 0.092675 <= 0.118` (**+21.46%**), `mae_d = 0.060823 <= 0.076` (**+19.97%**), `mae_d0 = 0.197235 <= 0.264` (**+25.29%**)
    - Minimum regime headroom across all 20 regime axes: `memory.rec_rms = 0.072233 <= 0.085` (**+15.02%**) and `burst.rec_rms = 0.072252 <= 0.087` (**+16.95%**)
- **NOP** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-nop/bme-217-neurips-brainomni-a-brai__FJbdiQi`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `27/42` pass (`15` fail), early-rejected cleanly after `slip` (`rec_rms` lower bound `0.274657 > 0.082`), `total_verify_sec: 1.563`, `max_rss_mib: 500.78 MiB`.

**Final Decision**: Immediately approved as `ready_for_luna`.
