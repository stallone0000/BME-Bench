# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-217-neurips-brainomni-a-brain-foundati`

## Verdict: `ready_for_luna` (Score: **96 / 100**, Defects: **0**)

Task `bme-217-neurips-brainomni-a-brain-foundati` (theme `T01_BSP`, stack `neuro-signal`) passes all mandatory full-text paper/repo grounding, Day-1 anonymity, real-BME-systems authenticity, fairness/anti-shortcut, and native Harbor 0.28.0 receipt gates with zero defects.

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

| Check | Evidence | Status |
|---|---|---|
| `pub_year in (2025, 2026)` | `seed_spec.json` records `pub_year: 2025` (NeurIPS 2025, arXiv `2505.18185v3`) | PASS |
| Full-text `paper.pdf` & `paper.txt` on disk | `paper.pdf` resolves to a valid PDF 1.7 document (`2.9 MiB`); `paper.txt` is `88,915` chars (`>= 14,000` chars) | PASS |
| `PROVENANCE.md` section-to-repo mapping | Explicitly maps §2.1, §2.2 Fig. 1, Appendix B.1/B.2/G, §2.2 Eq. 4 / Appendix K Table 10, §2.2 Eqs. 1–5 / §4.2 Table 4, and §2.3 to `factory/utils.py`, `model_utils/module.py`, `model_utils/vq.py`, `model_utils/loss.py`, `braintokenizer/model.py`, `braintokenizer/metrics.py`, and `brainomni/model.py` | PASS |
| Official `upstream-repo/` & exact `head_sha` | `git -C upstream-repo rev-parse HEAD` = `340d6b5aba886af76b217272cdb3251651e9bf16`, exact match to `seed_spec.json` | PASS |
| Substantive source-code integration on critical path | `environment/spatial.py` retains upstream `ForwardSolution` and `BackWardSolution` verbatim from `model_utils/module.py` and executes `ForwardSolution` inside `device.field` on every invocation; `environment/codec.py` retains `EuclideanCodebook` and `RVQ.encode` from `model_utils/vq.py` and executes `RVQ` in both candidate encoding (`run.run`) and verifier decoding (`grade.py`); `environment/losses.py` retains `get_pcc`, `compute_l1_loss`, `get_time_loss`, and `get_frequency_domain_loss` from `model_utils/loss.py`. Role B proved `c2_standalone_bypass == 0.0` (blocked via isolated `/opt/array` worker assembly with `/workspace` stripped from `sys.path`). | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)

- **Agent-visible provenance check** (`instruction.md`, `task.toml`, `environment/**`): Case-insensitive grep for paper title (`brainomni`), all author names/surnames (`qinfan`, `ziyun`, `thwaites`, `woolgar`, `xiao`, `cui`, `chen`, `wu`, `zhou`, `zhang`, `bowen`, `chao`, `siqi`), venue (`neurips`), arXiv/bioRxiv IDs (`2505.18185`, `arxiv`, `biorxiv`), DOIs, and GitHub/GitLab/HTTP(S) URLs returned **0 leaks** (only the required institutional MIT copyright notices `Copyright (c) 2025 OpenTSLab` and `Copyright (c) Meta Platforms, Inc. and affiliates.` appear in `environment/LICENSE`, with zero paper title, author names, venue, IDs, or URLs, consistent with benchmark-wide `LICENSE` retention).
- **Local environment & mirror leak check** (entire `tasks/bme-217-neurips-brainomni-a-brain-foundati/`): Case-insensitive grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authorized container & runtime hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps the default `root` user, enforces 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), snapshots frozen modules into `/opt/array/`, runs 100% offline deterministically (`gpus = 0`, no `docker-compose.yaml` required), and uses `569.1 MiB` peak worker RSS (`<= 3072 MiB` / `3 GiB`).
- **Authentic biomedical signal-processing physics**: Solves a unified mixed EEG (scalp potential) + MEG (axial gradiometer + magnetometer) 64-sensor lead-field inverse and rate-constrained neural telemetry coding problem over 16 dipole sources (`T = 512` at `256 Hz`), with per-channel delayed sensor memory, drifting + broadband per-modality references, 16 completely absent channels, 16-sample block packet erasures, 16-sample block contact-impedance fault bursts, DCT-II neural PSD priors, and 4-stage binary-sign Residual Vector Quantization (`RVQ`) optimizing joint waveform, spectral-magnitude, and first-difference field fidelity. Not a JSONL puzzle and not a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **No algorithm recipe leak**: `instruction.md` and `environment/CONTRACT.md` specify the physical acquisition equation, noise/fault distributions, packet bit semantics, decoder behavior, hard limits, and exact scoring formulas without leaking closed-form solver recipes (no mention of block-EM, preconditioned CG, multiple-choice knapsack, or Cholesky lattice beam search).
- **Non-cheating oracle**: `solution/solve.sh` only splices `solution/spatial.inc` and `solution/codec.inc` into the marked `# BEGIN EDIT` / `# END EDIT` regions of `/workspace/spatial.py` and `/workspace/codec.py`; it never accesses `/tests/`.
- **Strong baseline discrimination (Role B `b-controls/`)**:
  - `c1_nop` (starter): `reward = 0.0` (`12/82` pass)
  - `c2_standalone_bypass`: `reward = 0.0` (`3/4` pass, blocked by isolated `/opt/array` assembly)
  - `c3_decoupled_nomem_unif`: `reward = 0.0` (`12/82` pass)
  - `c4a_strong_huber_lsca` (exact `M`/ref/DCT + sample Huber IRLS + `L`-weighted scalar RVQ): `reward = 0.0` (`24/82` pass, fails 14 families & all 5 pooled axes)
  - `c4b_optrec_lsca_codec` (near-Bayes block-EM recover + `L`-weighted scalar RVQ): `reward = 0.0` (`69/82` pass, fails 12 families on `mae_f`/`mae_d`)
  - `c4c_optrec_lsca_delta_codec` (near-Bayes block-EM recover + time+delta scalar knapsack RVQ): `reward = 0.0` (`75/82` pass, fails 7 families on `mae_d`)
  - `c4d_group_huber_optcodec` (16-sample block RMS Huber IRLS + full joint field RVQ): `reward = 0.0` (`57/82` pass, fails 13 families on `rms_z`/`rms_h`)
  - `c0_blind_independent_opt` (Role B independent blind solver): `reward = 1.0` (`82/82` pass)

### Ground-Truth Spot-Check (`tests/grade.py` & `tests/worker_harness.py` vs `environment/CONTRACT.md`)

1. **Calibrated forward attention lead field (`device.field` vs `make_leadfield`)**: Verified algebraically that `query = sqrt(17) * [log(p0), log(p1)]` with `p0[:, :16] = (max(L, 0) + 0.02) / S_c` and `p1[:, :16] = (max(-L, 0) + 0.02) / S_c` cancels the `1 / sqrt(17)` attention scaling inside `ForwardSolution(34, 2, 0.)` so `ref_field(query, gain)` exactly reproduces `L` while running genuine PyTorch scaled dot-product attention. Also verified `J = idct(..., type=2, norm="ortho")` matches the stated `dct(..., type=2, norm="ortho")` Gaussian PSD prior, delayed memory uses true `Y` clamped at `t=0`, fault counts satisfy `n_fault <= (n_del - 1) // 2` (`< 50%` of delivered blocks), and `fstd in [0.5, 2.0]`.
2. **Exact metric formulas, dtypes & thresholds (`compute_metrics`)**: Verified `Q` uses `REF_RVQ.decode` on CPU `int64` tensors promoted from `float32` to `float64`, `WIN_F32 = torch.hamming_window(512, periodic=True, dtype=torch.float32)` multiplied with `float64` `P`/`Y` before `torch.fft.rfft(..., n=512, dim=-1, norm="ortho")` over all 257 bins, `Δ` uses `[:, 1:] - [:, :-1]`, equality passes (`val <= lim`), and all 5 pooled ceilings (`0.0645`, `0.0575`, `0.172`, `0.0975`, `0.208`) and 5 regime ceilings (`0.0818`, `0.0785`, `0.182`, `0.104`, `0.218`) match `CONTRACT.md` verbatim.
3. **Edit-region AST, hard limits & unprivileged isolation (`validate_edit_region`, `validate_outputs`, `worker_harness.py`)**: Verified byte-identical outer template checks (both `spatial.py` and `codec.py` terminate with `    # END EDIT\n`), single 4-space non-decorated method AST validation, `|Z| <= 10`, stage 3 gated on stage 2, `optional_bytes <= budget`, unprivileged `nobody` execution in `0555` read-only `code_dir`, zero stdout/input mutation checks, cross-worker/post-batch determinism (`rtol=1e-11, atol=1e-11`, exact `words`), 30 s per-call timeout, and `3072 MiB` peak RSS check.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

Both Harbor receipts share identical `task_checksum` (`a50910aee20f7933136fddfb690ffb7775e4a3511c4af87d0dcd931c6470fbc5`) and post-date all task file modifications (`2026-12-30 19:02:36` vs Harbor runs `2026-12-31T05:51:09Z` / `05:53:45Z`):

- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-oracle/bme-217-neurips-brainomni-a-brai__PsCrARK`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `reward_valid: true`, `exception_info: null`
  - `verifier/results.json`: `82/82` pass (`0` fail), `elapsed_sec: 117.789` (`5.09×` margin under `600 s`), `worker_peak_rss_mib: 569.1` (`<= 3072 MiB`)
  - Fair oracle headroom:
    - Pooled: `rms_z = 0.051775` (`+19.73%`), `rms_h = 0.045885` (`+20.20%`), `mae_p = 0.139390` (`+18.96%`), `mae_f = 0.078680` (`+19.30%`), `mae_d = 0.167724` (`+19.36%`) — all `>= 15%`.
    - Worst regime: `rms_z = 0.062195` (`+23.97%`), `rms_h = 0.063883` (`+18.62%`), `mae_p = 0.144141` (`+20.80%`), `mae_f = 0.083327` (`+19.88%`), `mae_d = 0.172954` (`+20.66%`) — all `>= 15%`.
- **NOP** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-217-neurips-brainomni-a-brain-foundati-nop/bme-217-neurips-brainomni-a-brai__forZqVx`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `reward_valid: true`, `exception_info: null`
  - `verifier/results.json`: `12/82` pass (`70` fail across all 13 hidden regimes + all 5 pooled metrics), `elapsed_sec: 23.958`.

**Final Decision**: Approved immediately as `ready_for_luna`.
