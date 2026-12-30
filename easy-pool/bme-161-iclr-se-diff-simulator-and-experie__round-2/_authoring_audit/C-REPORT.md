# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-161-iclr-se-diff-simulator-and-experie` (Round 2)

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Defects**: **0**  
**Harbor 0.28.0 Receipts**: `oracle = 1.0` (`53/53`, `99.21 s`, `1779.84 MiB`), `nop = 0.0` (`15/53`, `9.46 s`, `1729.14 MiB`)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

- **Seed metadata (`seed_spec.json`)**: `pub_year = 2026`, venue `ICLR`, title *SE-Diff: Simulator and Experience Enhanced Diffusion Model for Comprehensive ECG Generation*, arXiv `2511.09895v2`, repo `https://github.com/ignite-abd/se-diff`, pinned `head_sha = dd0a476d490a1ae3dbfd346e9ce57820014ff907`.
- **On-disk full-text artifacts**:
  - `paper.pdf`: exists (`3,294,988` bytes, valid `%PDF-1.7` header, SHA-256 `7e9e292e86d9cb2bcf872b120959c933a5c0b4a4778d8a9d97bbf1cea275b161` matching `PROVENANCE.md`).
  - `paper.txt`: exists (`81,585` bytes >= 14,000-char minimum, SHA-256 `7ac2d2b7943686169ca15fdecd71b0db937d2c716c1b038f653516cbb9853c68` matching `PROVENANCE.md`).
- **Upstream repo verification**:
  - `upstream-repo/` exists with `git rev-parse HEAD == dd0a476d490a1ae3dbfd346e9ce57820014ff907` and remote `https://github.com/ignite-abd/se-diff`.
  - `PROVENANCE.md` maps concrete paper sections/equations (§2.1, §2.2, §3.1, §3.2, §3.3, §3.5, §4.1, §4.3, Appendices B, C, F) to upstream repo files (`vae/vae_model.py`, `utils/simulator_trainer.py`, `train.py`, `generate.py`, `evaluation_metrics.py`) and cleanly distinguishes upstream code from Round 1/Round 2 benchmark extensions.
- **Substantive upstream execution-path integration**:
  - `environment/vae/vae_model.py` directly embeds upstream `VAE_ResidualBlock` and `MiniDecoderMSE` (exact forward/init definitions, configured at `target_len=300, base=32`).
  - `environment/utils/frontal.py` directly embeds upstream `LEAD_IDX` and `interlead_constraint_loss`.
  - `environment/utils/simulator_trainer.py` preserves upstream `get_simulator_loss` clean-latent decoding (`x0_pred -> decoder -> permute -> beat_losses`), and `environment/engine.py` fixes the 1000-step linear diffusion schedule.
  - Role B's `ctrl2_bypass` confirms `standalone-bypass == 0.0` (caught immediately on all standalone and visit probes by the verifier's decoder forward pre-hook checking `1` call and `x0_pred` agreement to `1e-12`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Full-tree case-insensitive audit** across `tasks/bme-161-iclr-se-diff-simulator-and-experie/` (covering `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`):
  - **0 matches** for paper title (`SE-Diff`, `Simulator and Experience`), authors (`Xiaoda`, `Kaiqiao`, `Yuhao`, `Xiao Luo`, `Yizhou`, `Wei Wang`, `Carl Yang`), venue (`ICLR`), arXiv/bioRxiv/DOI (`2511.09895`, `arxiv`, `biorxiv`, `doi.org`), repo URLs (`ignite-abd`, `github`, `gitlab`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 1200.0`, `agent.timeout_sec = 3600.0`. No `[verifier.environment]` section present.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Biomedical systems authenticity**: Genuine physiological signal-processing and latent-diffusion supervision task combining:
  - 500 Hz 12-lead dynamical ECG forward model (`utils/plant.py`) with Einthoven/Goldberger projection `M`;
  - Frontal-plane inter-lead differential constraints (`utils/frontal.py`) and 16-pair log-magnitude FFT spectral supervision coupled to the `MiniDecoderMSE` latent denoiser (`vae/vae_model.py`, `utils/simulator_trainer.py`);
  - Causal 5-visit longitudinal calibration with resting drift (`load`, `sd`), 4-mode cross-visit rate adaptation with unknown subject-specific `(g, tau)`, unrecorded terminal provocation (segment 10), per-beat trigger jitter, limb cable reseat permutations (`S_3`), finite respiratory chest electrode strip sensitivity (`D`, `F`, `belt`, `bias`), unknown analog low-pass pole `p` + high-pass IIR filter `hp`, AR(1) colored measurement noise, abrupt step + burst motion artifacts, and follow-up chest channel outages.
- **Container & resource compliance**:
  - `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, pins single-threaded BLAS/OpenMP (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), and runs 100% offline deterministically.
  - Peak RSS across parent + 2 spawned workers is `1779.84 MiB <= 3072 MiB` (well within the `<= 3 GiB` limit); runtime is `99.21 s <= 1200 s`.
- **Immutable digest verification**: All 6 immutable files (`engine.py`, `utils/__init__.py`, `utils/plant.py`, `utils/frontal.py`, `vae/__init__.py`, `vae/vae_model.py`) in `environment/` match the SHA-256 digests enforced by `tests/run_verifier.py`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Non-triviality & anti-shortcut**: Joint non-convex inverse problem across 5 causal visits coupling 95 resting morphological states, 8 subject-specific rate-adaptation parameters `(log g, log tau)`, discrete `S_3` limb permutations, moving chest strip geometry `(D, F)`, analog low-pass pole `p`, 8-DOF jitter, and missing chest leads. Neither self-fuzzable nor convex KKT; `CONTRACT.md` specifies exact laws and scoring without leaking closed-form solver recipes.
- **Oracle cleanliness**: Inspected `solution/solve.sh`, `solution/inverse.py`, and `solution/loss.py` — 100% self-contained physics/Bayesian information filter + autograd loss repair; zero `/tests/` access, zero monkey-patching, zero external I/O.
- **Discrimination control matrix (verified from `b-controls/r2/` receipts)**:
  - `nop` (Harbor): `reward = 0.0` (`15/53` passed, `38` failed).
  - `ctrl2_bypass` (decoder bypass): `reward = 0.0` (`15/53` passed; caught by forward pre-hook).
  - `ctrl3_decoupled` (static per-visit OLS): `reward = 0.0` (`20/53` passed; fails all 4 regimes & pooled).
  - `ctrl4_strong_competent` (genuinely strong classical baseline implementing AR(1) whitening, step/burst masking, 6-way `S_3` permutation search, joint GN over `r_95/jitter/D/F/p`, 95x95 Kalman prior, and nominal `g=1, tau=[5,3,12,7]` carryover): `reward = 0.0` (`23/53` passed; **fails all 30 quantitative SLA checks** across all 4 regimes & pooled, e.g. Pooled Voltage `13.62 > 7.589 µV`, Outage `14.64 > 9.986 µV`, Guidance `6.46% > 2.62%`).
  - `ctrl5_r1_winner` (archived Round-1 winning solver): `reward = 0.0` (`23/53` passed; **fails all 30 quantitative SLA checks**, e.g. Pooled Voltage `42.86 > 7.589 µV`, Guidance `20.44% > 2.62%`).
- **Fairness & oracle headroom**: Every continuous SLA check (30/30 across 4 hidden regimes + Pooled) achieves **`16.26%` to `31.62%` oracle headroom** (all `>= 15%`), with zero flaky host-load microbenchmarks.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Verified directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-161-iclr-se-diff-simulator-and-experie-{oracle,nop}` (both receipts strictly newer than the latest file mtime in `tasks/bme-161-iclr-se-diff-simulator-and-experie/`):

| Run | Trial ID | `reward.txt` | `exception_info` | `reward_valid` | Checks | Runtime (s) | Peak RSS (MiB) |
|---|---|---:|---|---|---:|---:|---:|
| **Oracle** | `bme-161-iclr-se-diff-simulator-a__GJrvobD` | `1.0` | `null` | `true` | `53 / 53` | `99.211` | `1779.84` |
| **Nop** | `bme-161-iclr-se-diff-simulator-a__QkrEppS` | `0.0` | `null` | `true` | `15 / 53` | `9.458` | `1729.14` |

Oracle pooled metrics vs ceilings: Voltage `6.031 <= 7.589 µV` (`20.53%`), Slew `0.250 <= 0.3535 mV/s` (`29.40%`), Response `10.445 <= 12.843 µV` (`18.67%`), Late `5.732 <= 7.270 µV` (`21.16%`), Outage `8.320 <= 9.986 µV` (`16.69%`), Guidance `2.038% <= 2.620%` (`22.23%`). Minimum headroom across all 30 regime+pooled checks: `16.26%` (`Cable reseat` Outage: `7.788 <= 9.300 µV`).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Limb permutations, chest reference mixing, and analog IIR front-end (`tests/workloads.py`)**:
   - Verified all 6 matrices in `LIMB_PERMS` correspond exactly to permutations of `(RA=0, LA=I, LL=II) -> (r, l, f)` with `I' = l - r, II' = f - r`.
   - Verified chest strip mixing `V_ref = W @ V - bias @ [I', II']^T` with per-beat Gaussian weights normalized over `k = 0..5` using `sigma_spatial = 0.47`, and zero-initial-state IIR recursions `L[n] = p L[n-1] + (1-p) s[n]`, `H[n] = hp H[n-1] + L[n] - L[n-1]`. Exact match to `CONTRACT.md`.
2. **Decoded-state training residuals & guidance metric (`tests/run_verifier.py`)**:
   - Verified `reference_losses_from_decoded` computes `D = 500 * diff(h_dec)`, `F = plant.drive(eta, u, phase) - h_dec[..., :-1]`, direct MSE over `(4, 12, 299)`, frontal 6-lead parent combinations matching `utils/frontal.py` using unprojected decoded parent states, and 16-pair `log(0.05 + |rfft(x - mean(x))|)` MSE on bins `1..24` inclusive.
   - Verified `Guidance %` uses `G = grad_{eps}(L[0] + L[1] + 10 * L[2])` and `100 * ||Gfit - Gtrue|| / (||Gzero - Gtrue|| + 1e-12)` with `Gzero` zeroing `(A, B)` while keeping decoded-state decay. Exact match to `CONTRACT.md`.
3. **Physical envelope, cross-visit segment-10 carryover, and SLA ceilings (`tests/workloads.py` & `tests/run_verifier.py`)**:
   - Verified `check_physical_envelope` enforces `w in [0.035, 0.50]`, `|c|+|d| <= 2.95`, `|A|+|B| <= 6000`, `min_{u in [-1,1]} diff(c + u*d) >= 0.04` (exact via endpoints `u in {-1, +1}`), and query voltage guard (`4.8 mV` generation / `5.0 mV` submission).
   - Verified `h` carries unchanged from unrecorded segment 10 into the next visit's segment 0 while `r` drifts by `0.55 * load @ z + sd * e` at visits `1..4`, and verified all 30 ceilings in `CEILINGS` and all 6 axis formulas match `CONTRACT.md` verbatim.

---

## 7. Final Approval

All mandatory engineering, authenticity, anonymity, fairness, discrimination, and Harbor 0.28.0 verification gates pass with **0 defects** and **96 / 100**. Approved as **`ready_for_luna`**.
