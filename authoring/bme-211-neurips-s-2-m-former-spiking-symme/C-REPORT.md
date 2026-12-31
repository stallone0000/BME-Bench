# Role C Independent Audit Report — `bme-211-neurips-s-2-m-former-spiking-symme` (Round 2)

- **Verdict**: `ready_for_luna`
- **Score**: `96 / 100`
- **Defects**: `0`
- **Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme`
- **Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-211-neurips-s-2-m-former-spiking-symme`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding — **PASS**

- **Paper metadata (`seed_spec.json`)**: `pub_year = 2025` (NeurIPS 2025, `arXiv:2508.05164v2`), *S²M-Former: Spiking Symmetric Mixing Branchformer for Brain Auditory Attention Detection*.
- **Full-text artifacts on disk**:
  - `authoring/.../paper.txt`: exists, `101,144` bytes (`>= 14,000` chars), verified full paper text matching the NeurIPS 2025 preprint.
  - `authoring/.../paper.pdf`: exists, valid PDF v1.7 (`pdfinfo`: 28 pages, `1,166,564` bytes).
- **Upstream repository (`authoring/.../upstream-repo`)**:
  - Exists and matches exact `head_sha`: `cd851f1a0bcc44b797777e57798c00a2cb3f3400`.
- **Crosswalk & substantive critical-path integration (`PROVENANCE.md` vs `environment/circuit.py` vs `upstream-repo/model_zoo/S2MFormer.py`)**:
  - `PROVENANCE.md` explicitly maps paper sections/equations (§3.1 eq 1, A.2 eqs 20–22, §3.3.3 eqs 13–15, §3.3.4 eqs 16–19, §3.3 Fig 2, A.1/§4, A.6–8) to exact line ranges in `model_zoo/S2MFormer.py` and data-loading scripts.
  - Direct source inspection confirms `environment/circuit.py` ports `ChannelWisePLIFNode.neuronal_charge` (`Charge`), `SGCM.forward` (`Gate`), `ConvModule` (`Local`), `MPTM.forward` (`Guide`), and `Branch_Block.forward` (`DualBlock`) on the critical evaluation path (`DualBlock.observe`), and Role B proved `02_standalone_bypass == 0.0` (`1/55`).

---

## 2. Day-1 Anonymity & Hygiene Check — **PASS**

- **Provenance & PII grep across `tasks/bme-211-neurips-s-2-m-former-spiking-symme/`**: **0 matches** for paper title/acronyms (`S2M`, `Branchformer`), authors, venue (`NeurIPS`), arXiv/bioRxiv IDs, DOI, GitHub/GitLab URLs, dataset names (`KUL`, `DTU`, `AVGC`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T07_NRE"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]` block.
- **Docker hygiene**: No stray `bme-211` verification images left in Docker.

---

## 3. Real-BME-Systems Authenticity Gate — **PASS**

- **Container & runtime (`environment/Dockerfile`)**: Uses authorized `bmebench-base-neuro-signal:arm64`, retains default root user, pins 2-thread BLAS/OMP/Torch execution, runs 100% offline deterministically on CPU, peak RSS `723.27 MiB` (`<= 1536 MiB` contract limit and well below `3 GiB`).
- **Authentic biomedical computation**: 64-channel, 4-bank asynchronous wearable auditory EEG inverse source estimation and Bayesian ensemble uncertainty propagation under unlogged packet-wise gain switching, dual reference-path switching, contact-state-dependent impedance-motion coupling (`(u[r,c] + beta[c]*d[s])*R[t,b]`), 8-state Markov contact attenuation/bridging faults, correlated telemetry fragment erasures, and propagation through the nonlinear four-step spiking dual-stream branchformer (`DualBlock.observe`). Not a stdin/stdout puzzle or black-box ML wrapper.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate — **PASS**

- **No algorithm leakage & non-cheat oracle**: `CONTRACT.md` specifies only the calibrated forward acquisition physics, interface, resource budgets, and loss definitions—no solver recipe. `solution/solve.sh` and `solution/receiver.inc` implement pure numerical inference (`numpy`/`scipy`/`numba`) and do not inspect `/tests/` or cheat.
- **Fairness & headroom**: All 42 continuous SLAs pass on oracle with **`+15.37%` to `+68.16%` headroom** (`>= 15%` everywhere; minimum `+15.37%` on `Asymmetric bridges / E`). No timing component in the score; verifier wall time `58.59 s` gives `10.24×` margin under `600 s`.
- **Wrong-control & Round-1 winner discrimination (`authoring/.../b-controls/results/`)**:
  - `01_nop` (Harbor): `reward = 0.0` (`5/55`)
  - `02_standalone_bypass`: `reward = 0.0` (`1/55`, caught by `integrity_and_anti_bypass`)
  - `03_decoupled_static`: `reward = 0.0` (`13/55`, fails all 6 regimes + pooled)
  - `04_r1_winner_replay` (Round-1 `gpt-6.2-sol medium` winning strategy): `reward = 0.0` (`19/55`, fails all 6 regimes + pooled; 36/42 SLAs failed)
  - `05_strong_competent_no_beta_d`: `reward = 0.0` (`14/55`, fails all 6 regimes + pooled; 41/42 SLAs failed)
  - `06_oracle_restore_point_propagate`: `reward = 0.0` (`48/55`, fails 4 regimes + pooled on `S` & `U`)
  - `07_strong_two_stage_ablation`: `reward = 0.0` (`39/55`, fails 5 regimes + pooled; 16/42 SLAs failed)

---

## 5. Native Harbor 0.28.0 Receipts Verification — **PASS**

Inspected Role B's actual Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Freshness & checksum match**: Latest task file mtime is `2026-12-31 17:08:46 +0800`; oracle started `17:12:15 +0800`, nop started `17:13:37 +0800`. Both trials share identical `task_checksum = 066874edd5fd2777131e668600ed9c5dfaef8957344b5642c1e6c2e96bab0b9a`.
- **Oracle (`bme-211-neurips-s-2-m-former-spi__7PUQwDB`)**:
  - `verifier/reward.txt == 1.0`, `reward_valid == true`, `exception_info == null`.
  - `verifier/results.json`: `55/55` pass (`0` fail) across all 10 families; probes `3.87 s` / `655.17 MiB` RSS; scored batch `42.78 s` / `723.27 MiB` RSS; total verifier time `58.59 s`.
- **Nop (`bme-211-neurips-s-2-m-former-spi__SwGLgJq`)**:
  - `verifier/reward.txt == 0.0`, `reward_valid == true`, `exception_info == null`.
  - `verifier/results.json`: `5/55` pass (`50` fail), verifier time `9.42 s`.
- **Frozen copies match**: `cmp -s` confirmed byte-for-byte identity between `environment/circuit.py` == `tests/frozen_circuit.py` and `environment/receive.py` == `tests/frozen_receive.py`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`) — **PASS**

1. **Onset-sensitive monitoring losses (`tests/verify.py:293-313` vs `CONTRACT.md:54-60`)**: Confirmed exact match for `W`, `D`, `A` (union of first 6 rows of each `0 -> faulty` transition for `t >= 1`, halting early upon return to intact state, ignoring faults active at `t = 0`, including guards/missing rows), `F = 0.85*W + 0.15*D`, `M = 0.5*D + 0.5*A`, and guaranteed non-emptiness (`workloads.py:_has_all_contact_sets`).
2. **Unlogged analog front-end & acquisition physics (`tests/workloads.py:251-351` vs `CONTRACT.md:27-46`)**: Confirmed exact match on `D_CONTRAST`, packet gain levels `{0.62, 1.0, 1.46}` with `[0.98, 1.02]` jitter and probs in `[0.15, 0.55]`, reference path flipping in `[0.18, 0.70]`, bank-centered `u[r,c]` from `U(-0.55, 0.55)`, `beta[c] ~ U(0.6, 1.2)`, AR(1) `Z` with `rho in [0.1, 0.95]` and 128-row scale blocks `U(3,5) * {1, 1.65}`, fragment erasure (`p_frag = 0.60`, `0.80` for Intermittent link, `0.0` for probes), and guard NaNs at `[0, 1, N-2, N-1]`.
3. **Spiking instrument evaluation, acceptance table & repeatability (`tests/verify.py:217-269, 315-333`, `tests/workloads.py:15-23` vs `CONTRACT.md:7-11, 62-79`)**: Confirmed exact `[64, N-64)` crop, CPU float32 `DualBlock.observe` followed by float64 averaging over the 8 histories before `E` (MAE), `S` (MSE), `U` (MSE), exact cell-by-cell identity of all 42 unrounded inclusive ceilings, exact `raw_bytes + 4096` serialization allowance (`allow_pickle=False`), `1e-8` mean agreement, and exact bipartite-matching permutation repeatability (`1e-10`).
