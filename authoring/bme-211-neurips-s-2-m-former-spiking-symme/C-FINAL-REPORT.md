# Role C Final Gate Adjudication Report — `bme-211-neurips-s-2-m-former-spiking-symme`

- **Task ID**: `bme-211-neurips-s-2-m-former-spiking-symme` (`T07_NRE`, `neuro-signal`, CPU-only / `gpu_required = false`)
- **Final Status**: `finalized`
- **Difficulty Label**: `sol62-medium-unsolved-0of1` (`gate_mode = sol62_medium_x1`, `round = 2`)
- **Audit Score**: `96 / 100`
- **Verified UTC**: `2026-12-31T09:35:41Z`

---

## 1. Harbor 0.28.0 Difficulty Gate Adjudication (`gpt-6.2-sol medium`) — **VALID 0/1 FAILURE**

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-211-neurips-s-2-m-fo-r2-a1-1798708776/bme-211-neurips-s-2-m-former-spi__ni7wX2C`
- **Checksum Integrity**: `task_checksum = 066874edd5fd2777131e668600ed9c5dfaef8957344b5642c1e6c2e96bab0b9a` matches verbatim across:
  - Harbor Oracle (`bme-211-neurips-s-2-m-former-spi__7PUQwDB`): `reward = 1.0`, `reward_valid = true`, `exception_info = null` (`55/55` pass).
  - Harbor Nop (`bme-211-neurips-s-2-m-former-spi__SwGLgJq`): `reward = 0.0`, `reward_valid = true`, `exception_info = null` (`5/55` pass).
  - Harbor `gpt-6.2-sol medium` (`bme-211-neurips-s-2-m-former-spi__ni7wX2C`): `reward = 0.0`, `reward_valid = true`, `exception_info = null` (`33/55` pass, `22/55` fail).
- **Execution Validity (`agent/codex.txt`, `trial.log`, `result.json`)**:
  - Zero Harbor, Docker, or proxy/rate-limit errors (`elapsed_sec = 908.47 s`, 75 turns, 52 command executions, `7,765` reasoning output tokens).
  - The solver read `CONTRACT.md`, `circuit.py`, `receive.py`, and `smoke.py`, built a substantial Numba-accelerated Bayesian/EM inference module (`receiver_model.py`), wrote its own multi-regime synthetic diagnostic benchmark (`/tmp/eeg_check.py`), and passed **13/13** non-SLA verifier checks:
    - `integrity_and_anti_bypass`: `3/3` pass (frozen `receive.py`, frozen `circuit.py` prefix, zero tampering).
    - `interface_probes_and_determinism`: `7/7` pass (`13.78 s`, peak RSS `723.26 MiB <= 1536 MiB`, exact repeat determinism `0.00e+00`, mean agreement `<= 8.88e-16`).
    - `scored_batch_execution_and_contracts`: `3/3` pass (`227.74 s <= 480 s`, peak RSS `761.07 MiB <= 1536 MiB`, all 60 recordings passed array/bounds/serialization/mean contracts).
- **Root Cause of Genuine Failure (`20/42` SLAs passed, `22/42` SLAs failed)**:
  - Cross-checking `tests/workloads.py` and `tests/verify.py` against `environment/CONTRACT.md` confirms zero task or grader bugs and zero hidden traps (oracle passes all 42 SLAs with `>= +15.37%` headroom).
  - As confirmed directly in `agent/codex.txt` (lines 47, 68, 99, 109, 114, 139), the solver's inference struggled with the genuine coupled biomedical signal-processing complexity—specifically joint identifiability of unlogged packet-wise gain switching (`{0.62, 1.0, 1.46}`), dual reference-path switching, contact-state-dependent motion coupling `(u[r,c] + beta[c]*d[s])*R[t,b]`, and correlated telemetry erasures—leaving packet gain misclassifications (`0.62 -> 1.01`, `1.0 -> 1.48`) that degraded spectral entropy (`E`), warning-sensitive contact detection (`F`), fused spiking output (`U`), and cortical MAE (`C`):
    - **Pooled**: passed `M` (`+20.4%`) and `S` (`+22.4%`); failed `F` (`0.0438 > 0.0339`, `-29.3%`), `C` (`0.1244 > 0.1231`, `-1.0%`), `E` (`0.0463 > 0.0292`, `-58.6%`), and `U` (`0.0949 > 0.0775`, `-22.5%`).
    - **Regime failures**: failed at least 1 SLA in all 6 regimes (`Slow reference motion`: 1/6; `Intermittent link`: 2/6; `Asymmetric bridges`: 3/6; `Low gain`, `Blink and mains surge`, `Broadband pickup`: 4/6 each, with worst shortfall `Low gain / E = 0.0731 vs 0.0279`, `-162.0%`).

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity Check — **PASS**

- **Full-Text 2025 Paper**:
  - `authoring/.../paper.txt`: present, `101,144` bytes (`>= 14,000` chars), full text of NeurIPS 2025 (`arXiv:2508.05164v2`, 11 Nov 2025).
  - `authoring/.../paper.pdf`: present, valid PDF 1.7, 28 pages, `1,166,564` bytes.
- **Official Upstream Repository**:
  - `authoring/.../upstream-repo/`: present, verified git HEAD `cd851f1a0bcc44b797777e57798c00a2cb3f3400`.
- **Provenance Crosswalk**:
  - `authoring/.../PROVENANCE.md`: present, documents exact NeurIPS 2025 venue and line-level mapping between paper sections/equations (§3.1 eq 1, A.2 eqs 20–22, §3.3.3 eqs 13–15, §3.3.4 eqs 16–19, §3.3 Fig 2, A.1/§4, A.6–8) and upstream files (`model_zoo/S2MFormer.py`, `tools/data_loader_subject_dependent.py`, `tools/function.py`).
- **Provenance & Anonymity Leak Scan (`tasks/bme-211-neurips-s-2-m-former-spiking-symme/`)**:
  - **0 leaks** across all task files for paper title/acronyms, authors, venue, DOI/arXiv/GitHub URLs, dataset names, usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), `labdata`, `/data/shared`, and domestic mirror URLs.
  - Exact byte identity confirmed for `environment/circuit.py == tests/frozen_circuit.py` and `environment/receive.py == tests/frozen_receive.py`.
