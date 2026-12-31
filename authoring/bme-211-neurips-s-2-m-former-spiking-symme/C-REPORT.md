# Role C Independent Audit Report — `bme-211-neurips-s-2-m-former-spiking-symme`

**Verdict:** `ready_for_luna`  
**Score:** `97 / 100`  
**Real Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification
- **Publication Year & Venue (`seed_spec.json`):** `pub_year = 2025`, NeurIPS 2025 (*S²M-Former: Spiking Symmetric Mixing Branchformer for Brain Auditory Attention Detection*, arXiv:2508.05164v2).
- **Full-Text Paper Artifacts on Disk:**
  - `authoring/bme-211-neurips-s-2-m-former-spiking-symme/paper.pdf`: Valid PDF 1.7 (`%PDF-`, 28 pages via `pdfinfo`, 1,166,564 bytes).
  - `authoring/bme-211-neurips-s-2-m-former-spiking-symme/paper.txt`: Exists and is 101,144 bytes (well above the 14,000-char minimum).
- **Official Upstream Repository:**
  - `authoring/bme-211-neurips-s-2-m-former-spiking-symme/upstream-repo/` exists with verified `HEAD` SHA `cd851f1a0bcc44b797777e57798c00a2cb3f3400` matching `seed_spec.json` and remote `https://github.com/jackiewang9811/s2m-former`.
- **Crosswalk & Critical-Path Source Integration (`PROVENANCE.md` vs `environment/circuit.py` vs `upstream-repo/model_zoo/S2MFormer.py`):**
  - `PROVENANCE.md` maps concrete paper sections/equations (`§3.1 eq 1, A.2 eqs 20–22`, `§3.3.1–3.3.4 eqs 6–19`, `§3.3 Fig 2`, `A.1 & §4`, `A.4 Table 7`) to exact upstream files/line numbers (`model_zoo/S2MFormer.py`, `model_zoo/conv.py`, `tools/data_loader_subject_dependent.py`, etc.).
  - Direct side-by-side inspection confirms `environment/circuit.py` genuinely ports the upstream PyTorch forward paths: `ChannelWisePLIFNode.neuronal_charge` (`Charge`), `SGCM.forward` (`Gate`), `ConvModule.forward` + `channel_shuffle` (`Local`), `MPTM.forward` (`Guide`), `MS_SSA.scaled_dot_product_attention_kv` (`Coactivity`), and `Branch_Block.forward` (`DualBlock`).
  - Critical execution path is enforced: `tests/verify.py` verifies exact byte-for-byte SHA-256 of `/workspace/receive.py` (`ad27424e...`) and the frozen instrument prefix of `/workspace/circuit.py` (`126709f2...`), and scores candidate ensembles through an immutable copy (`tests/ref_circuit.py`, byte-for-byte identical to `environment/circuit.py`). Role B proved `02_standalone_bypass` scores `0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- **Agent-Visible & Task-Root Scan (`tasks/bme-211-neurips-s-2-m-former-spiking-symme/`):**
  - Case-insensitive grep across all files in `tasks/bme-211-neurips-s-2-m-former-spiking-symme/` confirmed **ZERO** matches for paper title/terms (`s2m`, `branchformer`, `symmetric mixing`), author names, venue (`NeurIPS`), arXiv/bioRxiv IDs, DOIs, GitHub/GitLab/HTTP URLs, dataset names (`KUL`, `DTU`, `AV-GC`), `spikingjelly`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - No hidden dotfiles in the task directory.
- **`task.toml` Metadata:** `author_name = "BME-Bench"`, `category = "T07_NRE"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity Audit
- **Domain Computation:** Authentic wearable auditory EEG inverse problem coupled with nonlinear spiking neural circuit uncertainty propagation:
  - Jointly infers 10 latent AR(2) cortical/ocular/50 Hz line sources, 64-channel 8-state Markov electrode contact/attenuation/directional-electrolyte-bridge states, and per-packet ($\pm 2$-sample) multi-bank timing skews across 4 unsynchronized 16-channel banks with missing samples.
  - Propagates an 8-trajectory calibrated posterior ensemble through the frozen 4-step spiking temporal-frequency dual-branch circuit (`DualBlock.observe`: 5-band differential entropy, LIF threshold-reset neurons, gated channel mixer, multiscale shuffled convolutions, membrane-potential-aware token mixer) to match expected spectral entropy (`E`), binary spatial spiking events (`S`), and pooled dual-branch fusion outputs (`U`).
- **Docker & Runtime Hygiene:**
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, pins 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically on CPU, and stays well within the `<= 3 GiB` RAM budget (oracle peak RSS: `695.3 MiB`).
  - `solution/solve.sh` and `solution/receiver.inc` do not read `/tests/`, do not mutate inputs, and use deterministic seeding (`default_rng(163)`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit
- **Non-Triviality & Zero Recipe Leakage:** Not a self-fuzzable puzzle or convex KKT problem; requires coupled discrete-continuous inference (packet lags + 64×N Markov contact states + 10-D AR(2) smoother) plus spatio-temporally correlated posterior sampling through discontinuous spiking resets. `CONTRACT.md` defines the exact generative model, taps, and SLAs without leaking any inference algorithm recipe.
- **Role B Discrimination Controls (`authoring/.../b-controls/results/`):**
  - `00_blind_reference_pass` (independent solver built solely from `CONTRACT.md`): **1.0** (`50/50`) — proves fairness and solvability without solution access.
  - `01_nop`: **0.0** (`3/50`).
  - `02_standalone_bypass`: **0.0** (`30/50`; fails `F7` SHA-256 integrity, all 6 pooled caps, and 12/12 regimes).
  - `03_decoupled_static`: **0.0** (`32/50`; fails all 6 pooled caps and 12/12 regimes).
  - `04_strong_competent_baseline` (exact AR(2) banded Kalman smoother + exact 8-state HMM + per-packet alignment + intact-only channel weighting + diagonal jitter): **0.0** (`33/50`; fails 5/6 pooled axes `M, C, E, S, U` and **12/12 regimes across all 6 families**).
  - `05_exact_restore_point_propagate` (near-Bayes `restore`, point-estimate `propagate`): **0.0** (`45/50`; fails pooled `S` and 4 regimes across 3 families).

---

## 5. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)
1. **Observation Clock & Packet Skew Sign (`tests/workloads.py` L206–215 vs `CONTRACT.md`):** Confirmed `tau = t + offsets[b, t // 32]` for `t in [2, N-2)`, `offsets[0, :] == 0`, `offsets[1:, :] in {-2..2}`, rows `{0, 1, N-2, N-1}` strictly `NaN`, and contact Markov state indexed by observation row `t`. Exact match.
2. **Cropping, Windowing & Float32→Float64 Tap Averaging Order (`tests/verify.py` L222–245 vs `CONTRACT.md`):** Confirmed `[64, N-64)` cropping for `C, E, S, U` (and full `[0, N)` including guards/NaNs for `F, M`), complete 128-sample windows with stride 64, CPU `float32` call into `RefDualBlock.observe`, conversion to `float64` before averaging the 8 histories and squaring against truth, and exact tap shapes `(W, 8, 5)`, `(W, 4, 8, 128)`, `(W, 4, 8, 104)`. Exact match.
3. **SLA Thresholds, Dynamic `M` Scaling, Serialization & Order-Invariant Determinism (`tests/verify.py` L22–39, L186–220, L266–326, L493–536 vs `CONTRACT.md`):** Confirmed unrounded inclusive `<=` bounds matching the contract table verbatim, `M_cap = 0.0615 * (h / 0.02)**0.25`, 4096-byte `.npy`/`.health.npy` overhead allowance, input/mean immutability checks, and canonical order-invariant sorting for the `<= 1e-10` determinism check (`dm=0.00e+00 dh=0.00e+00 dp=0.00e+00`). Exact match.

---

## 6. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
Inspected artifacts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-211-neurips-s-2-m-former-spiking-symme-oracle`):**
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, verifier runtime `12.10 s` (vs `600 s` timeout = `49.6×` margin).
  - `verifier/results.json`: `50/50` passed across all 9 families (`F0`–`F8`), `receive_elapsed_sec = 6.68 s`, `peak_rss_mib = 695.3 MiB <= 3072 MiB`.
  - **Fair Oracle Headroom (all `>= 15%`):**
    - Pooled: `F +47.0%`, `M +26.9%`, `C +21.4%`, `E +20.5%`, `S +21.5%`, `U +28.4%`.
    - Worst Individual Regime: `+29.1%` (`S` on `R08_line_ocular_surge`) to `+45.4%` (`M` on `R05_fast_contact_chatter`).
- **Nop (`bme-211-neurips-s-2-m-former-spiking-symme-nop`):**
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, verifier runtime `4.52 s`.
  - `verifier/results.json`: `3/50` passed (`47` failed due to `NotImplementedError` in `DualBlock.restore`).

---

## 7. Non-Blocking Observations (No Repair Required)
- `PROVENANCE.md` responsibly flags that the upstream GitHub repo lacks an explicit root license file; redistribution rights should be reviewed prior to public external release.
- `seed_spec.json` originally marked `needs_gpu: true`, whereas the benchmark inference instrument cleanly runs offline on CPU (`gpus = 0` in `task.toml`, 6.7 s runtime), which is consistent and efficient.
