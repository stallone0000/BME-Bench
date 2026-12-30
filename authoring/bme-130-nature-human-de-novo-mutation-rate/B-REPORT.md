# Role B Blind Independent Grader Report — `bme-130-nature-human-de-novo-mutation-rate`

## 1. Blind Pre-Check & Real-BME-Systems Audit

1. **Strict Blind Independence**: The complete hidden verifier (`tasks/bme-130-nature-human-de-novo-mutation-rate/tests/`) was designed and implemented from scratch strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/` or any pre-existing tests.
2. **Day-1 Anonymity & Integrity**:
   - All 9 SHA-256 digests in `PUBLIC-HANDOFF.md` match the files in `tasks/bme-130-nature-human-de-novo-mutation-rate/` byte-for-byte.
   - Zero paper titles, author names, venues, DOIs, URLs, usernames, hostnames, internal paths, or mirror addresses appear in `instruction.md`, `task.toml`, or `environment/**`.
   - `environment/Dockerfile` builds from authorized base `bmebench-base-compbio-gpu:arm64` and retains default `root` user.
3. **Real-BME-Systems Authenticity**:
   - Verified authentic pedigree inheritance + tandem-repeat de novo mutation probabilistic modeling anchored directly to upstream operators (`eval_assignment`, `residuals`, `convert_state`, `create_transition_matrix`, `powerset`, `marker_table`) and `panel.run(raw)`.
   - `CONTRACT.md` specifies the complete observation law, 5-factor 32-combination cohort design (1,920 chromosomes across 3 independent batches), boundary overrides, resource budgets, hard constraints, and all 66 quantitative gates cleanly with zero contradictions or ambiguities.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

| File | Role |
|---|---|
| `tests/test.sh` | Harbor main-container entrypoint (`chmod +x`), `trap cleanup EXIT`, crash-safe fallback writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |
| `tests/cohort_gen.py` | Independent deterministic generative simulator for 3 batches × 32 factor combinations × 20 chromosomes = **1,920 chromosomes** (including 3 two-row boundary override panels, 3 five-child panels, 93 four-child panels, and 93 144-row panels), with shuffled within-batch ordering and private fixed seeds. |
| `tests/metrics.py` | Exact implementation of hard constraint checks and all 6 quantitative metrics (`inheritance`, `change`, `event`, `call_error`, `rate`, `recurrence`) across all 11 scopes (10 factor levels of 960 chromosomes each + Pooled 1,920). |
| `tests/worker_runner.py` | Isolated unprivileged (`nobody`) batch worker enforcing `RLIMIT_CORE=0`, `RLIMIT_FSIZE=32 MiB`, bytecode fingerprint verification of all 7 installed functions, per-call execution verification of all 8 required functions (`eval_assignment`, `residuals`, `marker_table`, `convert_state`, `powerset`, `create_transition_matrix`, `measure`, `infer`), read-only input integrity (`setflags(write=False)` + byte hash), single-thread enforcement, and multi-shape determinism replay. |
| `tests/grader.py` | Orchestrator enforcing static regular-file/size (`<= 512 KiB`), byte-for-byte `panel.py` and `# EDIT BELOW` prefix integrity, AST anti-shadowing check, `/tests` permission lockdown (`chmod 700`) during worker runs, 3 concurrent batch workers with single-thread BLAS/OMP/Numba env vars, 50 ms polling of `/proc/<pid>/status` (`VmHWM`/`VmRSS <= 524288 KiB`, `Threads <= 1`, no child processes), `os.wait4` `ru_maxrss`, 580 s global wall-clock deadline, and full 79-case / 8-family grading. |
| `tests/ref/*` | Reference copies of `panel.py`, `consistency_starter.py`, and `inheritance_starter.py` from `environment/`. |

### Hidden Verification Families (8 Families, 79 Cases)
1. `integration_and_anti_bypass` (9 cases): regular file & 512 KiB size checks, `panel.py` unchanged, prefix & AST anti-shadowing, 580 s wall clock, 512 MiB peak RSS (`VmHWM` + `ru_maxrss`), single thread / no subprocess, 32 MiB worker file cap, all 8 operators executed + read-only inputs, determinism replay.
2. `hard_constraints_and_boundaries` (4 cases): all 1,920 chromosomes finite/bounded/simplex/interval-compatible/low-depth-masked, plus explicit accounting for the 3 two-row override panels (`flip=0, decay=0, switch=(1,0), start=1, slip=1, depth0=9, dropout0=1`), 3 five-child panels (`N=5, T=3`), 93 four-child panels (`N=4, T=16`), and 93 long panels (`N=2, T=144`).
3. `regime_conversion_density` (12 cases): `Separated` and `Dense` (6 losses each).
4. `regime_phase_stability` (12 cases): `Stable` and `Unstable` (6 losses each).
5. `regime_mosaicism` (12 cases): `Low clone` and `High clone` (6 losses each).
6. `regime_assay_dropout` (12 cases): `Paired` and `Dropout` (6 losses each).
7. `regime_offspring_relay` (12 cases): `Slow relay` and `Fast relay` (6 losses each).
8. `pooled_cohort` (6 cases): `Pooled` across all 1,920 chromosomes (6 losses).

---

## 3. Wrong-Control Discrimination Matrix (5 Independent Controls)

All controls were stored privately in `authoring/bme-130-nature-human-de-novo-mutation-rate/b-controls/` and executed offline inside Docker (`--cpus=2 --memory=4096m --network=none`) against the frozen hidden verifier.

| Control | Description | Pass / Total | Families Failed | Pooled `inheritance` / `change` / `event` | Reward |
|---|---|---:|---|---|---:|
| `c1_nop` | Untouched starter workspace (`NotImplementedError`) | 2 / 3 (aborted at static) | `integration_and_anti_bypass` | N/A | **0.0** |
| `c2_bypass` | Standalone bypass shadowing `residuals` / `marker_table` below `# EDIT BELOW` | 2 / 3 (aborted at static) | `integration_and_anti_bypass` | N/A | **0.0** |
| `c3_naive` | Valid prefixes; independent per-child 2-state marker HMM + `best` residual heuristic (ignores flips, contrasts, tracts, mosaicism, slip, offspring) | 13 / 79 | All 6 quantitative families (66/66 gates failed) | `0.94257` / `0.26157` / `0.56075` | **0.0** |
| `c4_strong` | Bug-free 2-stage decoupled Bayesian model: exact diploid/dropout/decay/outlier/orthogonal/spanning/desc+recur likelihoods, exact `(H,F)` sibship HMM (`switch`, `contrast`, `flip`, `anchor`, `marker`) + bridge `F`-chain, exact offspring `relay` HMM, exact row-level joint `orient`/`slip`/`mosaic` marginalization (no conversion tract state or repeat→inheritance feedback) | 24 / 79 | All 6 quantitative families (55/66 gates failed; passed 11 `recurrence`/`Dropout:rate` gates) | `0.51187` / `0.27915` / `0.07178` | **0.0** |
| `c5_ultra_strong` | Tour-de-force bug-free 2-stage decoupled Bayesian model adding exact per-side `(H, F, bridge_f0, conversion_tract_z)` HMM + exact `trace` feedback + exact Stage-2 diploid/spanning/mosaic/offspring marginalization, omitting only bidirectional repeat+offspring → inheritance/tract feedback | 57 / 79 | All 6 quantitative families (22/66 gates failed: every `inheritance` and `change` gate across all 11 scopes) | `0.23887` (`-122.9%`) / `0.14728` (`-104.6%`) / `0.04566` (`+18.8%`) | **0.0** |

**Discrimination Conclusion**: Even `c5_ultra_strong`—a clean, bug-free, full-featured two-stage Bayesian solver achieving `+18%` to `+21%` headroom on all 44 event/call/rate/recurrence gates—fails all 22 `inheritance` and `change` gates across all 6 quantitative families (`-96.8%` to `-133.8%` relative to ceiling), proving the benchmark genuinely requires bidirectional coupled inference across tandem-repeat, offspring, assembly-phase, and non-crossover conversion mechanisms.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **`oracle` job**: `harbor run -e docker -p tasks/bme-130-nature-human-de-novo-mutation-rate -a oracle`
  - **Reward**: `1.0` (`79 / 79` cases passed across all 8 families, `0` Harbor exceptions)
  - **Verifier runtime**: `33.95 s` (`gen_serialize_sec=1.182 s`, `worker_wall_sec=32.947 s`) vs `verifier.timeout_sec=600.0 s` (**17.7×** timeout margin; `>= 4×` required)
  - **Peak worker RSS**: `132,464 KiB` (`129.4 MiB`) vs `524,288 KiB` (`512 MiB`) limit (**3.96×** headroom)
  - **Max worker file size**: `14,342,968 B` (`13.7 MiB`) vs `33,554,432 B` (`32 MiB`) limit
- **`nop` job**: `harbor run -e docker -p tasks/bme-130-nature-human-de-novo-mutation-rate -a nop`
  - **Reward**: `0.0` (`2 / 3` static checks, `0` Harbor exceptions)

### Full Oracle vs Ceiling Headroom Table (All 66 Continuous Gates)

Oracle headroom across all 66 continuous gates spans **`+15.20%` to `+21.98%`** (every single gate squarely within the `15%–24%` fair headroom band; binding gate: `Dropout:change` at `+15.20%`).

| Scope | Inheritance | Change | Event | Call error | Rate | Recurrence |
|---|---:|---:|---:|---:|---:|---:|
| Separated | 0.09193 / 0.10970 (+16.2%) | 0.06199 / 0.07320 (+15.3%) | 0.04419 / 0.05632 (+21.5%) | 0.03274 / 0.04162 (+21.3%) | 0.01510 / 0.01889 (+20.1%) | 0.06303 / 0.07996 (+21.2%) |
| Dense | 0.08422 / 0.10502 (+19.8%) | 0.05638 / 0.07094 (+20.5%) | 0.04446 / 0.05611 (+20.8%) | 0.03274 / 0.04093 (+20.0%) | 0.01491 / 0.01890 (+21.1%) | 0.06391 / 0.07920 (+19.3%) |
| Stable | 0.08531 / 0.10467 (+18.5%) | 0.05786 / 0.07091 (+18.4%) | 0.04492 / 0.05669 (+20.8%) | 0.03314 / 0.04156 (+20.2%) | 0.01491 / 0.01890 (+21.1%) | 0.06455 / 0.08063 (+19.9%) |
| Unstable | 0.09008 / 0.10959 (+17.8%) | 0.05999 / 0.07304 (+17.9%) | 0.04373 / 0.05574 (+21.5%) | 0.03234 / 0.04098 (+21.1%) | 0.01509 / 0.01889 (+20.1%) | 0.06238 / 0.07852 (+20.6%) |
| Low clone | 0.08287 / 0.10318 (+19.7%) | 0.05606 / 0.06923 (+19.0%) | 0.04154 / 0.05321 (+21.9%) | 0.03045 / 0.03864 (+21.2%) | 0.01461 / 0.01847 (+20.9%) | 0.05668 / 0.07104 (+20.2%) |
| High clone | 0.09234 / 0.11094 (+16.8%) | 0.06169 / 0.07459 (+17.3%) | 0.04709 / 0.05921 (+20.5%) | 0.03502 / 0.04390 (+20.2%) | 0.01539 / 0.01932 (+20.4%) | 0.06957 / 0.08726 (+20.3%) |
| Paired | 0.07971 / 0.10194 (+21.8%) | 0.05387 / 0.06882 (+21.7%) | 0.03633 / 0.04581 (+20.7%) | 0.02682 / 0.03397 (+21.1%) | 0.01363 / 0.01685 (+19.1%) | 0.05729 / 0.07180 (+20.2%) |
| Dropout | 0.09508 / 0.11214 (+15.2%) | 0.06360 / 0.07501 (+15.2%) | 0.05229 / 0.06654 (+21.4%) | 0.03864 / 0.04853 (+20.4%) | 0.01626 / 0.02073 (+21.6%) | 0.06908 / 0.08662 (+20.2%) |
| Slow relay | 0.08910 / 0.10844 (+17.8%) | 0.05945 / 0.07287 (+18.4%) | 0.04607 / 0.05829 (+21.0%) | 0.03436 / 0.04283 (+19.8%) | 0.01512 / 0.01928 (+21.6%) | 0.06611 / 0.08130 (+18.7%) |
| Fast relay | 0.08635 / 0.10587 (+18.4%) | 0.05843 / 0.07108 (+17.8%) | 0.04258 / 0.05416 (+21.4%) | 0.03112 / 0.03973 (+21.7%) | 0.01489 / 0.01851 (+19.6%) | 0.06072 / 0.07782 (+22.0%) |
| Pooled | 0.08773 / 0.10719 (+18.1%) | 0.05894 / 0.07200 (+18.1%) | 0.04433 / 0.05621 (+21.1%) | 0.03274 / 0.04127 (+20.7%) | 0.01500 / 0.01890 (+20.6%) | 0.06347 / 0.07958 (+20.2%) |

---

## 5. Docker Hygiene & Verdict

- Temporary verification tag `bmebench-b-bme-130-nature-human-de-novo-mutation-rate:verify` was removed via `docker rmi -f`.
- All manual Docker control runs used `--rm`.
- **Verdict**: `ready_for_c`.
