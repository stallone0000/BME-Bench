# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-217-neurips-brainomni-a-brain-foundati` (Round 1)

## Verdict: `ready_for_luna` (Score: **97 / 100**, Defects: **0**)

Task `bme-217-neurips-brainomni-a-brain-foundati` (Round 1, theme `T01_BSP`, stack `neuro-signal`) passes all mandatory full-text 2025–2026 paper/repo grounding, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut/fairness, Round-0-winner failure, and native Harbor 0.28.0 receipt verification gates with **zero defects**.

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| `pub_year in (2025, 2026)` | `seed_spec.json` records `pub_year: 2025` (NeurIPS 2025, arXiv `2505.18185v3`) | PASS |
| Full-text `paper.pdf` & `paper.txt` on disk | `paper.pdf` resolves to a valid PDF 1.7 document (`3,027,345` bytes, 18 pages); `paper.txt` is `88,915` chars (`>= 14,000` chars) | PASS |
| `PROVENANCE.md` section-to-repo mapping | Explicitly maps §2.1, §3.1, Appendix E Alg. 1, §2.2 Fig. 1, Appendix B.1/B.2/G, §2.2 Eq. 4 / Appendix K Table 10, §2.2 Eqs. 1–5 / §4.2 Table 4, and §2.3 to `factory/utils.py`, `model_utils/module.py`, `model_utils/vq.py`, `model_utils/loss.py`, `braintokenizer/model.py`, `braintokenizer/metrics.py`, and `brainomni/model.py`, plus Round 1 engineering extension notes | PASS |
| Official `upstream-repo/` & exact `head_sha` | `git -C upstream-repo rev-parse HEAD` = `340d6b5aba886af76b217272cdb3251651e9bf16`, exact match to `seed_spec.json` (`https://github.com/opentslab/brainomni`) | PASS |
| Substantive source-code integration on critical path | `environment/spatial.py` retains upstream `ForwardSolution` and `BackWardSolution` verbatim from `model_utils/module.py` and executes `ForwardSolution` inside `device.field` on every invocation; `environment/codec.py` retains `EuclideanCodebook` and `RVQ.encode` from `model_utils/vq.py` and executes `RVQ` in both candidate encoding (`run.run`) and verifier decoding (`tests/verifier.py`); `environment/losses.py` retains upstream `get_pcc`, `compute_l1_loss`, `get_time_loss`, and `get_frequency_domain_loss` from `model_utils/loss.py`. Role B proved standalone bypass (`c2a_bypass_tamper_run` and `c2b_bypass_purity`) fails `0.0` via byte-identity checks + isolated read-only `/opt/array` worker staging | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)

- **Agent-visible & task-wide provenance check** (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`): Case-insensitive grep across the entire `tasks/bme-217-neurips-brainomni-a-brain-foundati/` tree for paper title (`brainomni`, `foundation model`), all author names/surnames (`qinfan`, `ziyun`, `thwaites`, `woolgar`, `xiao`, `cui`, `siqi`, `bowen`, `chao`), venue (`neurips`), arXiv/bioRxiv/DOI (`2505.18185`, `arxiv`, `biorxiv`, `doi.org`, `10.\d{4}`), and URLs (`http://`, `https://`, `github`, `gitlab`) returned **0 matches**. Only the two required institutional MIT copyright notices (`Copyright (c) 2025 OpenTSLab` and `Copyright (c) Meta Platforms, Inc. and affiliates.`) remain in `environment/LICENSE`, with zero paper title, author names, venue, IDs, or URLs.
- **Local environment & mirror leak check**: Case-insensitive grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **Public handoff integrity**: All 11 public files match their SHA-256 digests in `PUBLIC-HANDOFF.md` identically.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authorized container & runtime hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, enforces 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), preserves immutable reference copies in `/opt/array/`, runs 100% offline deterministically on CPU (`gpus = 0`), and peaks at `588.49 MiB` worker RSS (`<= 3072 MiB` / `3 GiB`).
- **Authentic biomedical signal-processing physics**: Solves a coupled multi-modal EEG (scalp potential) + MEG (axial gradiometer + magnetometer) 64-sensor lead-field inverse and rate-constrained 4-stage binary-sign RVQ neural telemetry problem over 16 dipole sources (`T = 512` at `256 Hz`), with unlogged front-end range switches redrawing separate signal-path (`g`) and reference-coupling (`a`) mismatches centered over connected leads per modality, per-channel delayed memory across erasures/switches, drifting + broadband per-modality references, 16 completely absent channels, 16-sample block erasures and contact-impedance fault bursts, DCT-II neural PSD priors, and requested half-second normalized differential playback across four absent sensor pairs. Not a JSONL puzzle and not a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **No algorithm recipe leak**: `instruction.md` and `environment/CONTRACT.md` define the exact physical acquisition model, switch/mismatch conventions, DCT-II prior, RVQ packet grammar, hard limits, and evaluation formulas without leaking solver recipes (no mention of high-pass change-point DP, variable-projection Gauss-Newton/PCG, Bayesian block-variance mixtures, multiple-choice knapsack, spectral magnitude projection, or Cholesky lattice beam search).
- **Non-cheating oracle**: `solution/solve.sh` only splices `solution/spatial.inc` and `solution/codec.inc` into the `# BEGIN EDIT` / `# END EDIT` regions of `/workspace/spatial.py` and `/workspace/codec.py`. Both `.inc` files implement pure numerical signal processing and rate-distortion optimization with zero `/tests/` reads or hardcoded test knowledge.
- **Role B wrong-control & Round-0-winner discrimination (`b-controls/r1_controls_summary.json` & `r1_final_archived_summary.json`)**: All **10/10** wrong controls fail with `reward = 0.0`:
  - `c1_nop`: `0.0` (`87/100`, fails 8/8 regimes & 5/5 pooled)
  - `c2a_bypass_tamper_run` (standalone bypass): `0.0` (`0/1`, blocked at integrity gate)
  - `c2b_bypass_purity` (stdout + input mutation): `0.0` (`1/95`, blocked by purity checks)
  - `c3_decoupled_static`: `0.0` (`87/100`, fails 8/8 regimes)
  - `c4a_strong_rec_scalar_rvq`, `c4b_strong_no_g_joint_rvq`, `c4c_strong_full_joint_cd`: all `0.0` (fail 8/8 regimes)
  - `archived/r0_winner` (**Round 0 winning strategy**): `0.0` (`57/63`, fails 5/5 completed regimes before early-stop)
  - `archived/strong_competent_baseline`: `0.0` (`94/100`, fails 3/8 regimes & 3/5 pooled axes: `rms_z = 0.06981 > 0.068`, `rms_h = 0.06512 > 0.0575`, `mae_d = 0.06421 > 0.060`)
  - `archived/event_agnostic`: `0.0` (`91/100`, fails 8/8 regimes on `mae_d = 0.13434 > 0.060`)

### Ground-Truth Spot-Check (`tests/generator.py`, `tests/verifier.py`, `tests/worker_runner.py` vs `environment/CONTRACT.md`)

1. **Forward attention encoding & acquisition physics (`generator.py`)**: Verified `_encode_leadfield` sets `query = sqrt(17) * [log(P0), log(P1)]` so `ForwardSolution(34, 2, 0.)` inside `device.field(query, gain)` cancels the `1/sqrt(17)` attention scaling and reproduces `L` to `< 1e-10`; verified clean within-type mean reference subtraction on `L`, orthonormal DCT-II prior (`idct(..., type=2, norm="ortho")` with `psd.sum(axis=1) == 512`), clamped delayed memory `M` from true `Y` prior to erasures/switches, 2–3 block-aligned switches (`>= 6` blocks each), connected-lead-centered `g`/`a` mismatch (`b_g in [0.20, 0.31]`, `b_a in [0.08, 0.20]`), per-kind reference waveforms (0.3–1.8 Hz sinusoid + `0.08*amp` walk + broadband), strictly `< 50%` delivered-block faults (`std in [0.5, 2.0]`), `>= 2` delivered sensors per kind per block, `len(H) == 16`, 4 disjoint same-kind absent pairs with `||L[i]-L[j]||_2 >= 0.35`, `start in [0, 384]` multiple of 8, and `budget in [1024, 1536]`.
2. **Metric formulas, dtypes & thresholds (`verifier.py:compute_metrics`)**: Verified `RVQ.decode` runs on CPU `int64` tensors promoted from `float32` to `float64`; `F` multiplies by `torch.hamming_window(512, periodic=True, dtype=torch.float32)` (promoted to `float64`) before `torch.fft.rfft(..., n=512, dim=-1, norm="ortho")` across all 257 bins; `D(V)` computes `(V[i, start:start+128] - V[j, start:start+128]) / ||L[i]-L[j]||_2` across all 4 pairs (512 entries); equality passes (`<=`); and all 5 pooled limits (`0.068`, `0.0575`, `0.183`, `0.106`, `0.060`) and 5 regime limits (`0.088`, `0.074`, `0.190`, `0.113`, `0.068`) match `CONTRACT.md` verbatim.
3. **Isolation, purity, edit AST & repeatability (`verifier.py` + `worker_runner.py`)**: Verified byte-identity of untouched modules and outer templates, single non-decorated 4-space method AST check, `nobody` (65534:65534) execution in `0555` empty `cwd`, audit-hook blocking of subprocess/network/writes and reads of `/tests`, `/workspace`, `/logs`, `/root`, `/data`, Python + OS fd 1/2 zero-output checks, input array & `p['L']` immutability checks, 30 s per-call timeout (including startup on call 1), `3072 MiB` peak RSS check, and both after-batch + fresh-worker repeatability checks (`words` exact, `Z` within `rtol=1e-11, atol=1e-11`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

Both Harbor receipts share identical `task_checksum` (`682e72e2a2bfa3907f315e38f21cdd5cb9709d52afb75e17197e0814afef66cb`) and post-date all task file modifications (latest task file mtime `2026-12-31 15:25:22 +0800`; oracle finished `15:26:14 +0800`, nop finished `15:26:50 +0800`):

- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-oracle/bme-217-neurips-brainomni-a-brai__fwiTRx6`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `100/100` pass (`0` fail), `total_elapsed_sec: 29.231` (`20.5×` margin under `600 s`), `max_call_sec: 2.0238` (`<= 30.0 s`), `max_rss_mib: 588.49` (`<= 3072 MiB`)
  - Fair oracle headroom (all `>= 15%`):
    - Pooled: `rms_z = 0.049995` (**+26.48%**), `rms_h = 0.046711` (**+18.76%**), `mae_p = 0.139878` (**+23.56%**), `mae_f = 0.078050` (**+26.37%**), `mae_d = 0.048305` (**+19.49%**)
    - Worst regime (across all 8 regimes / 40 axes): `rms_z = 0.059128` (**+32.81%**), `rms_h = 0.055063` (**+25.59%**), `mae_p = 0.153920` (**+18.99%**), `mae_f = 0.087461` (**+22.60%**), `mae_d = 0.052590` (**+22.66%**)
- **NOP** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-nop/bme-217-neurips-brainomni-a-brai__iMCMfVS`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `87/100` pass (`13` fail: all `8/8` `regime_slas` and all `5/5` `pooled_slas`), `total_elapsed_sec: 7.249`, `max_rss_mib: 560.36 MiB`.

**Final Decision**: Approved immediately as `ready_for_luna`.
