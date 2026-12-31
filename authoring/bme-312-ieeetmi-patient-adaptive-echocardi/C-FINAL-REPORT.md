# C-FINAL-REPORT — bme-312-ieeetmi-patient-adaptive-echocardi

**Verdict:** `finalized` · `sol62-medium-unsolved-0of1` · score **95** · round 1 · `gpu_required=false` (task.toml `gpus=0`, CPU-only verifier)

## 1. Difficulty gate (Harbor 0.28.0, gpt-6.2-sol, medium, x1)
Trial: `synth/harbor-jobs/bme-sol-bme-312-ieeetmi-patient--r1-a1-1798720777/bme-312-ieeetmi-patient-adaptive__zBxHzrM`

- **Valid execution:** `exception_info=null`, `reward_valid=true`, no rate limiting. Phases ran cleanly: env setup → agent (≈9 min) → verifier (127 s). trial.log has no Docker, proxy or auth errors. The task checksum (`4d9072f1…`) matches the round-1 Harbor oracle and nop jobs.
- **Real work:** 72 items, 54 `command_execution` items (all exit 0). The agent read CONTRACT.md and the scanner sources, then wrote `perception.py` (sparse spline deformable registration plus receiver gain/TGC calibration) and `selection.py` (batch planner for interface coverage and refresh). It built its own scanner proxy with nonrigid, clipping and clutter stress tests and tuned through about 15 iterations. smoke.py passed.
- **Failure cause (genuine):** 67/69 checks passed. The only 2 failures are both in regime `R4_moving_shadow_tgc`:
  - fast_recovery 0.030876 vs ceiling 0.0285 (−8.34 %)
  - interval 0.107775 vs ceiling 0.0995 (−8.32 %)

  All pooled SLAs, the integrity/anti-bypass checks, boundary checks, determinism checks and resource checks passed. The solver could not separate the moving distal acoustic shadow and depth-brightness change, which belong in X, from the fast-path gain/TGC drift, which is a receiver artifact. That separation is a genuine physics and signal-modelling problem. The agent's final message admits it missed an interval ceiling in its own local test.
- **Fairness check:**
  - CONTRACT.md discloses moving acoustic shadow and "global depth-dependent brightness changes … belong in X". It gives the scale ("local distal attenuation around 0.1 or greater", "sector-wide changes of a few hundredths").
  - It also publishes the per-regime ceiling table: fast recovery 0.0285, interval 0.0995.
  - The generator's R4 parameters (shadow 0.13–0.19, global TGC 0.030–0.052) are consistent with those disclosures.
  - The reference solution clears R4 with large margin: fast_recovery 0.0159 (44 % headroom) and interval 0.0625 (37 % headroom). A strong baseline (`cal_a_strong`) also fails R4.
  - Conclusion: no hidden trap and no grader bug.

## 2. Baselines
- Oracle = **1.0** and nop = **0.0** (0 exceptions), from Harbor jobs `bme-pf-…-ora-r1` / `-nop-r1` (checksum `4d9072f1…`) and `b-verify-jobs/…-oracle` / `-nop` (checksum `a1012ff5…`).
- B's 6/6 wrong controls all score 0.0.

## 3. Provenance (2025–2026 full text + official repo)
- `paper.txt`: 73,313 chars (≥ 14,000). `paper.pdf`: valid PDF, 14 pages, title matches.
- Venue: IEEE Transactions on Medical Imaging, 2026 (arXiv v2, May 2026).
- `upstream-repo/`: HEAD `5f57aba668eb34054b8ced817c666b7d18a51ca2`, matching PROVENANCE.md.
- `PROVENANCE.md` maps paper sections, equations and Algorithm 1 lines to repo files (`ulsa/agent.py`, `buffer.py`, `entropy.py`, `selection.py`, `transmit_time.py`, benchmarking scripts) and to the adaptations made in this task.

## 4. Anonymity / provenance-leak audit of `tasks/bme-312-…/`
- **Finding fixed:** `tests/__pycache__/*.cpython-312.pyc` had been created on the host at 20:37 during the earlier C audit, before the gate. They embedded the absolute host path `/data/shared/…`.
  - The solver never saw them: `tests/` is copied into the container only after the agent exits.
  - I deleted them. No source file changed. The Harbor task checksum went back to `a1012ff5…`, the exact content of B's verified oracle (1.0) and nop (0.0) receipts.
- **Re-scan after cleanup: zero hits** for:
  - user, host and group names: `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`
  - domestic mirror domains
  - paper and repo identifiers: GitHub, DOI, arXiv, IEEE/TMI, ulsa, tue-bmd, author surnames, paper title, any http(s) URL

  No binary files remain in the task.
