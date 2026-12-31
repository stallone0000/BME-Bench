# C-FINAL Report — bme-291-medicalimage-physics-informed-grap

**Verdict: FINALIZED — `sol62-medium-unsolved-0of1`** (round 2, score 93, theme T06_CPS, stack physics-robotics, CPU-only)

## 1. Difficulty gate (Harbor 0.28.0, codex `openai/gpt-6.2-sol`, effort medium, web search disabled)
Trial: `synth/harbor-jobs/bme-sol-bme-291-medicalimage-phy-r2-a1-1798720406/bme-291-medicalimage-physics-inf__4ewGGQs`
- `result.json`: `exception_info: null`, reward 0.0, 12:33:30Z→12:48:58Z (~15.5 min of a 3600 s budget), 1.15M input / 24.8k output tokens, not rate-limited.
- `task_checksum b15fdd81…71b5` is identical to the B-verify oracle (`__U5MtBQp`, reward 1.0, 71/71) and nop (`__SoZRJ96`, reward 0.0, 19/71) receipts, so all three runs graded the same frozen task.
- **Execution was valid.** `codex.txt` shows a few transient Responses-WebSocket/TLS reconnects at startup. The agent recovered and ran about 20 real shell commands in the container: it read CONTRACT.md and the fixed code, wrote a quadratic robust background fit and a joint complex-signal per-slab reconstruction (motion, beat amplitude, signal fraction, donor fold), built a scored-size synthetic stress harness, tried variants a–g, and ran smoke.py plus independent diagnostics, permutation and repeatability checks. Its final message admits that its own synthetic continuity errors were above the contract limits.
- **The verifier failed it on accuracy, not on the harness.** 31/71 checks passed. Integrity/anti-bypass (16/16), interface/repeatability (9/9), physical invariants (2/2) and resource budget (2/2) all passed. All 6 regimes plus the pooled group failed on accuracy: pooled Jet 0.0217 vs a 0.0105 ceiling (2.07×), Wall 0.0163 vs 0.0127, Continuity 0.00234 vs 0.00167, Momentum 0.00610 vs 0.00544, Blind 0.0188 vs 0.0173. R03 and R06 failed every metric. Verifier runtime was 205 s and peak RSS 89 MiB, well inside the budget.

## 2. Fairness audit
- CONTRACT.md fully specifies the forward model: the quadratic background with outlier statics, the five per-(slab, channel) parameters with ranges, rotation conventions, complex mixing with a donor before phase corruption, the noise and missingness model, graph operators J/L/C/M/T, all six error definitions, and all 42 ceilings. Its ceilings match `verifier.py` exactly (checked in an earlier C audit).
- The oracle has at least 15.63% headroom on every ceiling. The solver missed by 10–107% because it could not jointly invert the wrapped, fold-mixed, slab-varying encodings precisely enough. That is a genuine physics and inverse-problem difficulty, not a hidden trap. The interface and physics checks the solver passed show the harness itself is not the obstacle.
- `verifier.py` (last modified 12:21:19Z) and CONTRACT.md were not changed after the oracle, nop and solver runs.
- **No task or grader bug found, so no repair is needed.**

## 3. Provenance (private, authoring dir only)
- `paper.txt` is 67,613 chars (≥ 14,000 required). `paper.pdf` is a 15-page PDF 1.7. Both are symlinks into `prefetched/`.
- Paper: 2026 *Medical Image Analysis* 110, 103974 (arXiv v2, 20 Feb 2026).
- `upstream-repo/` contains main.py, transforms/, models/, segnn/, utils.py, datasets.py and a LICENSE, pinned at commit `901ba3ee…`. `UPSTREAM-LICENSE` is present.
- `PROVENANCE.md` gives the exact venue and maps paper sections and equations to upstream files: §3.2.4 Eqs. (1)–(2) to `transforms/fem.py` compute_jacobian/compute_laplacian; Eqs. (3)–(4) to `main.py` continuity/momentum residuals; §3.3 to utils metrics; §5 to compute_wss. It also records the round 1 and round 2 authored-extension boundaries.

## 4. Anonymity and provenance-leak scan of `tasks/bme-291-medicalimage-physics-informed-grap/`
The tree was grepped case-insensitively for:
- Anonymity terms: user and host names (zhousongtang, shiqilong, hongyisen, stallone, spark-7873, labdata), `/data/shared`, and domestic mirrors (tuna, aliyun, ustc, tsinghua, huaweicloud, douban, gitee, hf-mirror, modelscope, bfsu, sjtu).
- Provenance terms: `http`, `doi`, `arxiv`, `github`, the paper title fragments, all seven author surnames, the affiliations, the venue, the article number, `segnn`/`wandb`.

**Zero hits.** Files without hits: instruction.md, task.toml (author "BME-Bench"), environment/{Dockerfile, CONTRACT.md, main.py, smoke.py, transforms/}, solution/*, tests/*.

## 5. Final record
`C-FINAL-DGX.json`: status finalized, oracle 1.0, nop 0.0, real_systems_verified true, anonymity_clean true, gpu_required false.
