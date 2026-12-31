# C-FINAL — bme-297-miccai-pulmonary-embolism-risk-str

**Verdict: `finalized` · `sol62-medium-unsolved-0of1` · score 95/100 · round 1 · CPU only (gpus = 0)**

## 1. Gate trial (Harbor 0.28.0, codex `openai/gpt-6.2-sol`, effort medium)
Trial: `synth/harbor-jobs/bme-sol-bme-297-miccai-pulmonary-r1-a1-1798720413/bme-297-miccai-pulmonary-embolis__8xXp8fY`

- **The run was valid.** `exception_info = null`. The turn completed normally (`turn.completed`, 1.91M input / 25.7k output tokens) after 886 s of the 3600 s budget. The solver read CONTRACT.md, wrote its own phantom generator, profiled, ran row-permutation, repeatability and dropout checks, and passed smoke. It stopped by choice and admitted that "some local stress-test losses exceeded the contract ceilings".
- **Infra noise was transient and recovered.** Early in the run there were Codex model-refresh timeouts, an unavailable `codex_apps` MCP, 4 "workspace routing discovery" reconnects and 1 stream reconnect. One tool call also had a bad argument type. The agent kept working after every one of these (agent messages at lines 11, 27, 73 and 162 of 164). None of it affected the result.
- **Verifier result: reward 0.0, 89/107 checks passed.** Integrity and anti-bypass 36/36, invariance 5/5, boundary 10/10, all 4 regimes fully evaluated (1792/896/896/896 cases), budget passed (117 s, 563 MiB RSS).
- **All 18 failures are accuracy ceilings, not grader artifacts:**
  - **Registration D** fails in every regime: 0.25–0.35 against ceilings of 0.143–0.252, so 38–78 % over.
  - **Patent-spill S** fails in every regime, 53–357 % over.
  - **Boundary B** fails in every regime, 2–8 % over.
  - **Regime 1 (paired shadows)** also fails U, V and I.

  The task's difficulty sits exactly here: scanner-space shadows that look like defects shared by both passes, block-rigid motion estimation, and recovering pre-blur casts against dilution.
- **The task is fair.** The motion model, blur kernel, additive scanner profile, noise and dilution envelope and all metric definitions are fully specified in CONTRACT.md. No hidden traps or undocumented conventions were found. The reference solution (a robust scanner-profile fit, block-likelihood registration and a template cast search) reaches 1.0 with 15–28 % headroom on every axis. The solver never touched the tests.

## 2. Harbor receipts (same task checksum `6683807e…c25bc`)
| Run | Reward | Exception |
|---|---|---|
| oracle `b-verify-jobs/…-oracle/…__LUkVxbu` | 1.0 | none |
| nop `b-verify-jobs/…-nop/…__sJKPPBN` | 0.0 | none |
| sol62-medium `…__8xXp8fY` | 0.0 | none |

No task file has been modified since the gate trial started (20:33 local).

## 3. Provenance (authoring dir)
- `paper.pdf`: an 11-page MICCAI 2026 paper (arXiv 2606.25956v2). `paper.txt` is 30,022 characters, above the 14,000 minimum.
- `upstream-repo/`: the official repo, with `git rev-parse` at `5fc4598…0fc9`. The files it maps to are present: `models/gnn/vn_g.py`, `analysis/scores/qanadli.py`, `analysis/scores/mastora.py`, `data/utils/networkx.py` and `analysis/config.py`.
- `PROVENANCE.md` gives the exact venue and DOI, the Apache-2.0 attribution, and a map from paper sections (§2.1, §2.2 Fig. 2c, §3.1–3.2) to repo files.

## 4. Anonymity scan of `tasks/bme-297-…/` (including hidden files)
- **No hits** for host or user names (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`), domestic mirrors, author surnames, the paper title, venue, DOI, arXiv, GitHub or `creatis`/`genesis`.
- **The only regex hits are false positives:** "serva" inside "ob*serva*tion", and the standard `http://www.apache.org/licenses/` line in the Apache LICENSE text.
- No hidden files and no `__pycache__` in the task directory.

## 5. Score breakdown
I deducted 5 points because a few individual validation-margin bands (`G01_S`, `G02_D`, `G03_S`, `G04_S`) fall outside the target band on some validation seeds. All of them still pass with ≥ 13.9 % headroom.
