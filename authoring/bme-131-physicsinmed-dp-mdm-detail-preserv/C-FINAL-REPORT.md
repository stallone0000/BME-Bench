# Role C Final Gate Adjudication Report — `bme-131-physicsinmed-dp-mdm-detail-preserv`

- **Task**: `bme-131-physicsinmed-dp-mdm-detail-preserv` (`T02_BIIP_TECH` / `imaging-gpu`, CPU-only `gpus = 0`)
- **Final Status**: **`finalized`** (`sol62-medium-unsolved-0of1`, Round 1, Score `98/100`)
- **Verified UTC**: `2026-12-30T00:39:35Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Audit (`gpt-6.2-sol medium`, Round 1)
- **Trial Directory**: `synth/harbor-jobs/bme-sol-bme-131-physicsinmed-dp--r1-a1-1798590187/bme-131-physicsinmed-dp-mdm-deta__45izEK6`
- **Execution Validity**: **PASS** (zero Harbor/Docker/proxy infrastructure errors).
  - `result.json`: `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `elapsed_sec = 912.81` (`agent_execution = 776.5s`, `verifier = 119.1s`).
  - `agent/codex.txt`: `turn.completed`, 104 completed items, 36 shell commands (72 command execution events), 12,611 reasoning tokens (30,565 total output tokens).
  - The solver read `CONTRACT.md` and all shipped modules, built synthetic four-protocol test harnesses (`/tmp/mri_check.py`, `/tmp/mri_field.py`, `/tmp/mri_sparse.py`, `/tmp/mri_replay.py`), iterated through 11 variants (`variantA`–`variantK`), verified `python3 smoke.py`, verified byte-exact SHA-256 hashes of protected code, and confirmed byte-exact replay determinism in fresh interpreters.
- **Verifier Outcome (`34/62` passed, `0.0` reward)**:
  - `integrity_and_contract`: **29/29 PASS** (all 4 immutable module/prefix hashes valid, no disk writes, exact `4` `SAKE.project` and `600` calls each to `pc_mean`, `Prior.estimate`, and `Receiver.update` on all 24 trains).
  - `determinism_and_resources`: **4/4 PASS** (byte-exact replay on train 18, peak worker RSS `219.6 MiB < 3072 MiB`, peak container working set `381.61 MiB < 3072 MiB`, runtime `118.307s < 600s`).
  - `pooled_quality`: **1/5 PASS** (`Inlier` passed on 24/24 trains and pooled mean `0.0086085 <= 0.01105`, `+22.09%` headroom); failed all four remaining pooled axes and all 4 protocols (`0/24` trains fully passing):
    - `Detail`: `0.0169869` vs `0.00840` (`-102.22%`; oracle `0.0061494`, `+26.79%`) — worst on `periodic` (`0.0264223` vs `0.00971`, `-172.11%`).
    - `Unseen`: `0.0132633` vs `0.00868` (`-52.80%`; oracle `0.0047611`, `+45.15%`) — passed on only 4/24 trains.
    - `Decay`: `0.0098216` vs `0.00456` (`-115.39%`; oracle `0.0029871`, `+34.49%`) — `0/24` trains passed.
    - `Calibration`: `0.0052319` vs `0.00295` (`-77.35%`; oracle `0.0019315`, `+34.53%`) — `0/24` trains passed (shot error `J` was `0.00084–0.00308 rad`, while complex reconstruction error `E` was `0.00376–0.00738`).
- **Fairness & Root Cause Diagnosis**:
  - Cross-checked `tests/workloads.py` against `environment/CONTRACT.md`: all phantom bounds (`W0, F0 >= 0`, `W0 + F0 <= 1`, `R in [0, 120]`, `|f| <= 150 Hz`), affine drift bounds (`|P| <= [1.5, 2.0, 2.0]`, `P[:,0,:] == 0`), interference exclusions on shot 0 / navigators, and all 25 metric formulas/limits match `CONTRACT.md` verbatim. Zero task bugs or hidden traps exist.
  - The solver failed strictly due to genuine multi-echo MRI inverse-problem complexity: jointly resolving nonlinear wrapping $B_0$ off-resonance (up to $\pm 146$ Hz), chemical-shift water/fat interference, sharp $R_2^*$ decay transitions, fine structures under periodic/staggered/late undersampling, and clustered RF interference within the fixed 25-level 3-band VE-PC engine.

---

## 2. Reference Receipts (Native Harbor 0.28.0, Round 1)
- **Oracle (`bme-pf-bme-131-physicsinmed-dp-mdm-de-ora-r1`)**: `reward = 1.0`, `exception_info = null`, `62/62` passed (`35.323s`, peak worker RSS `219.69 MiB`, `>= 20.76%` headroom on all 25 continuous SLAs).
- **Nop (`bme-pf-bme-131-physicsinmed-dp-mdm-de-nop-r1`)**: `reward = 0.0`, `exception_info = null`.

---

## 3. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity Audit
- **Full-Text 2025 Paper**:
  - `authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/paper.pdf`: exists (`10,979,108` bytes, PDF 1.7).
  - `authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/paper.txt`: exists (`58,668` bytes, `>= 14,000` floor).
- **Official Upstream Repository**:
  - `authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/upstream-repo/`: exists, origin `https://github.com/yqx7150/dp-mdm`, pinned HEAD `e0e75f339a18a28b091567a19b4bd4ad9fdbd533`.
- **Provenance Mapping (`PROVENANCE.md`)**: exists with exact 2025 publication metadata (*Physics in Medicine & Biology* 70(11), 115004, DOI `10.1088/1361-6560/add83a`) and explicit Paper Sections/Equations/Algorithm 1 ↔ Upstream Repo Files mapping.
- **Zero Provenance & Anonymity Leaks in `tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/`**:
  - Verified via case-insensitive recursive grep across the entire task tree: **0 leaks** (only standard Apache 2.0 license URL in `LICENSE`, `engine.py`, `sampling.py`; zero paper title, authors, venue, DOI, repo URLs, local usernames, hostnames, internal paths, or domestic mirrors).
