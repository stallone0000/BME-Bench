# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-172-ieeetbme-tinymyo-a-tiny-foundation`)

**Verdict**: `ready_for_luna`  
**Audit Score**: **94 / 100**  
**Real Defects**: **0**  

---

## 1. Full-Text 2025–2026 Paper & Official Repo Verification (Iron Law) — PASS
- **Publication Year & Full Text**: `seed_spec.json` records `pub_year = 2026` (IEEE TBME, DOI `10.1109/tbme.2026.3736157`). Verified on disk:
  - `authoring/.../paper.pdf`: valid PDF document v1.7 (946 KB, 12 pages).
  - `authoring/.../paper.txt`: 69,630 characters (`>= 14,000` required), full text verified.
- **Official Upstream Checkout**: `authoring/.../upstream-repo/` exists with `git rev-parse HEAD == d4484feccf62eeec666380cb55b5d5b1d517cd71`, matching `seed_spec.json` (`head_sha`) and `PROVENANCE.md`.
- **Provenance Mapping & Substantive Code Integration**:
  - `PROVENANCE.md` maps Paper Sections III-A.1–5, III-B.1–2, III-C, IV-A–C, V, Fig. 1a–c, Fig. 2, Eqs. (1)–(3), and Tables II/V/VIII to concrete upstream repo files (`models/TinyMyo.py` exact line ranges, `tasks/pretrain_task_EMG.py`, `criterion/pretrain_criterion.py`, `config/experiment/TinyMyo_pretrain.yaml`, `config/model/TinyMyo_pretrain.yaml`, `ARES/...`).
  - `models/TinyMyo.py` SHA-256 (`5f71aa5813c3a3cb65f5800844b11b05f75d7a7bc1c4ca185c63965e0013c935`) matches `PROVENANCE.md`.
  - `environment/receiver.py` directly adapts the upstream RoPE multichannel masked EMG transformer (`RotaryPositionalEmbeddings`, `PatchEmbedWaveformKeepChans`, `PatchingModule`, `RotarySelfAttentionBlock`, `RotaryTransformerBlock`, `PatchReconstructionHead`, `TinyMyo` -> `Receiver`), loaded with 40,820 finite float32 parameters (`environment/params`, SHA-256 `92731c29793a391f61f745622a97e8d8aaad0fa9984213cfb4a2615b518cbb35`). `parity.py` / `results/parity.txt` confirm `0.0` max forward and backward discrepancy against the upstream `TinyMyo` class across 12, 14, and 16 channels.
  - Critical-path integration is enforced both mathematically (nonlinear companion stream `self.telemetry(U, case)`) and via forward-hook anti-bypass checks; Role B verified `ctrl2_standalone_bypass == 0.0`.

## 2. Day-1 Anonymity, Provenance Hygiene & `task.toml` Check — PASS
- **Agent-Visible Files** (`instruction.md`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/device.py`, `environment/receiver.py`, `environment/smoke.py`, `environment/LICENSE`, `environment/params`; no task-root `README.md`):
  - Verified all 9 SHA-256 checksums match `PUBLIC-HANDOFF.md` byte-for-byte.
  - Full-text regex scan confirms **zero** leaks of paper title (`TinyMyo`), author names (`Fasulo`, `Spacone`, `Ingolfsson`, `Yawei`, `Benini`, `Cossettini`), venue (`IEEE TBME`), DOI (`10.1109/tbme.2026.3736157`), arXiv ID (`2512.15729`), or repository URL (`pulp-bio/biofoundation`).
  - `environment/receiver.py` retains only the Apache-2.0 institutional copyright notice (`Copyright (C) 2025-2026 ETH Zurich, Switzerland`) alongside standard Apache-2.0 `environment/LICENSE`, per Apache-2.0 Section 4(c), without any author, paper, venue, DOI, or repo identifier.
  - `environment/params` verified to contain strictly 40,820 finite floating-point numbers (`[-0.7087, 1.1863]`).
- **Local Infra & Mirror Hygiene** (entire `tasks/bme-172-ieeetbme-tinymyo-a-tiny-foundation/`):
  - **Zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS
- **Authentic BME Computation**: Solves a realistic multichannel forearm surface-EMG inverse recovery problem combining:
  1. Five time-varying AR(2) stochastic muscle-group drives + low-frequency movement pickup + narrowband 50/60 Hz mains pickup.
  2. Calibrated 5-tap delayed MIMO volume-conduction mixing across 12–16 forearm electrodes (`device.electrodes`).
  3. Pre-encoding sensor contact blanking (`blank`) and post-encoding isolated/all-channel radio blackouts (`keep`).
  4. Nonlinear companion telemetry `D(U) = self.telemetry(U, case)` through the frozen 40,820-parameter RoPE masked EMG transformer under a strict 256 patch-embedded window budget.
  - Not a stdin/stdout JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets deterministic single-thread math variables (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically.
  - Aggregate peak memory `1698.7 MiB <= 3072 MiB` (55.3% of limit); verifier runtime `118.85 s <= 600 s` (5.05× margin).
  - Zero leftover temporary Docker images for `bme-172`.

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit — PASS
- **Non-Triviality & Anti-Leak**: The inverse problem is non-convex (coupled through 2-layer RoPE multi-head attention, LayerNorm, and GELU) with noisy raw/telemetry measurements and missing blackout patches, so it is neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem. `environment/CONTRACT.md` defines the forward model, scoring rules, and invariants without leaking any solver recipe.
- **Solution Cleanliness**: `solution/solve.sh` strictly preserves the frozen 586-line prefix of `receiver.py`, never touches `/tests/`, and implements a principled 4-stage homotopy/continuation solver with attention-detached patch-Jacobian banded-Cholesky preconditioned L-BFGS-B.
- **Role B Wrong-Control Matrix** (verified directly in `authoring/.../b-controls/logs/*/results.json` and `reward.txt`):
  - `ctrl1_nop` (Harbor `nop`): reward `0.0` (5/72 checks, 15/16 families failed).
  - `ctrl2_standalone_bypass`: reward `0.0` (6/72 checks; caught by `no_complete_device_eval`, `forward_bypass(net=0,blk0=1)`, and SLA/physical failures).
  - `ctrl3_decoupled_linear`: reward `0.0` (7/72 checks; passes hooks/physics, fails all 5 pooled axes and all 12 regimes).
  - `ctrl4_strong_lbfgs` (genuine competent banded-Cholesky whitened full-MAP L-BFGS-B, 240 evals): reward `0.0` (57/72 checks; passes hooks/physics, fails `pool_recv`, `pool_comp`, `R09_recv`, and all 12 regimes on `comp`).
  - `ctrl5_strong_gncg` (genuine competent damped Gauss-Newton + H0-preconditioned Krylov CG using forward-AD JVP + reverse VJP): reward `0.0` (30/72 checks; passes hooks/physics, fails all 5 pooled axes and all 12 regimes).
- **Headroom & Fairness**:
  - Pooled oracle headroom exceeds 15% on all 5 continuous axes: `lost +15.33%` (`0.0593 <= 0.070`), `recv +23.73%` (`0.0442 <= 0.058`), `spec +61.24%` (`0.0202 <= 0.052`), `act +60.01%` (`0.0099 <= 0.0248`), `comp +19.50%` (`0.5032 <= 0.625`); budget headroom `+19.5%` (`206/256`), `raw_rms` headroom `+18.6%` (`1.0177/1.25`).
  - Minor non-blocking note: 5 of 60 per-regime checks (`comp` on `R03`, `R05`, `R06`, `R08`, `R11`) have `11.16%–14.24%` headroom (`0.5917–0.6130 <= 0.690`); because companion residual RMS is inherently floor-bounded by statistical unit-variance telemetry noise (`~0.50–0.61` even for exact MAP) and the suite is deterministic with `> 7σ` separation, this is fair and non-flaky.

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check — PASS
- **Harbor `oracle` (`bme-172-ieeetbme-tinymyo-a-tiny__VjdrwPj`)**:
  - `verifier/reward.txt == 1.0`, `result.json` `verifier_result.rewards.reward == 1.0`, `exception_info == null`, `reward_valid == true`.
  - `verifier/results.json`: `72/72` passed across `16/16` families (`96` hidden windows), `elapsed_sec == 118.85 s`, `aggregate_rss_mib == 1698.7 MiB`, determinism `max_abs_diffs == 0.0` (`r11_w0`, `r0_w0`).
- **Harbor `nop` (`bme-172-ieeetbme-tinymyo-a-tiny__6JQMnuW`)**:
  - `verifier/reward.txt == 0.0`, `result.json` `verifier_result.rewards.reward == 0.0`, `exception_info == null`, `reward_valid == true`.
  - `verifier/results.json`: `5/72` passed (`67` failed across `15/16` families).
- **Timestamp & Checksum Consistency**: Both Harbor trials share `task_checksum = 373780372924edc1a01c28a45618bb4b395c01fb9f48ea398e518519690374ed` and executed immediately after the final `tests/verify.py` timestamp (`12:01:03` -> `04:01:04Z`).
- **Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`)**:
  1. **DFT PSD `P(X)`**: `torch.fft.rfft(S[active], n=200, dim=-1, norm="backward")`, squared magnitudes at slice `[:, 2:46]` (bins 2–45 inclusive = 20–450 Hz at 2000 Hz, unnormalized, no taper/doubling/log) — exact match.
  2. **Patch RMS `E(X)` & `lost`/`recv` Masks `M`/`V`**: `S[active].view(-1, 10, 20).pow(2).mean(-1).sqrt()`, `V = (~pad)[:, None] & keep_s`, `M = (~pad)[:, None] & (~keep_s)` — exact match.
  3. **AR(2) Zero-Init, 5-Tap MIMO Transfer & `q = 9/(n-5)` Scaling**: `sample_ar2` uses exact zero negative-index history with current-time indexing `a[t], b[t], sigma[t]`; `electrodes_ref` matches `device.electrodes` lag-flip indexing; regime limits scale waveform/spec/act by `q = 9/(n-5)` and hold `comp` at `0.690` with `val <= lim` — exact match.
  4. **Static Prefix Hash & Anti-Bypass Hooks**: `EXPECTED_DEVICE_SHA256`, `EXPECTED_PARAMS_SHA256`, and `EXPECTED_PREFIX_SHA256` in `tests/verify.py` match the actual files in `environment/` byte-for-byte.
