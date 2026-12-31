# Role C Final Gate — `bme-326-miccai-heterogeneity-adaptive-diff`

**Verdict:** `finalized` · **Label:** `sol62-medium-unsolved-0of1` · **Score:** 95 · **Round:** 0 · **GPU required:** no (`gpus = 0`, CPU verifier)

## 1. Difficulty gate (Harbor 0.28.0, `openai/gpt-6.2-sol`, effort `medium`, x1)
Trial: `synth/harbor-jobs/bme-sol-bme-326-miccai-heterogen-r0-a1-1798720641/bme-326-miccai-heterogeneity-ada__be5RRZ8`

- **Execution was valid.** `exception_info: null`, `reward_valid: true`. Env setup took 3 s, the agent ran for 6 min (38 turns, 22 real in-container commands: contract/code reads, schedule probing, edits, smoke runs, a 48×96×96 timing run and a determinism check). There were no rate-limit, proxy, Docker or Harbor errors. The only trial.log note is the routine "Skipping image OS validation".
- **Verifier:** 25/26 pass, reward 0.0, 108.4 s (limit 600 s), peak RSS 718.7 MiB (limit 3072 MiB). All AST/contract, invariant, determinism and edge-case checks passed, and every per-protocol individual limit was met.
- **The one failing gate:** aggregate `mean_lesion` = 0.079705 against a limit of 0.077, which is 3.51% over. The other means pass with 22–37% headroom (source, t2, interface, physio).
- **Why it is a genuine failure:** the solver over-protected physiologic hotspots (physio has +37% headroom) and under-restored the true lesion tissue class. That lesion-versus-physiology hotspot trade-off is exactly the core challenge stated in `instruction.md` and `CONTRACT.md`. The contract fully specifies the generative model (PSF, receive field, Rician magnitude, PET blur/shift/Poisson, `q_sample`), so the solver could have built its own simulator. It never validated quality locally and said so itself ("The hidden quality gates remain unverified").
- **Task and grader soundness:**
  - Oracle, nop and solver trials share the same task checksum (`9ac69cc0…f640f6c`). Oracle reward 1.0 (26/26, lesion mean headroom +18.35%); nop reward 0.0 (2/26). Both receipts post-date the last `tests/` edit (20:28 → 20:30).
  - The verifier uses fixed seeds (326301–326312), so results are deterministic.
  - Metric formulas and limits match `CONTRACT.md` (spot-checked in the earlier C audit).
  - No hidden trap, task bug or grader bug found. **No A/B repair needed.**

## 2. Absolute final gate: paper, repo and provenance
| Item | Result |
|---|---|
| `paper.txt` | 24,990 chars (≥ 14,000), full text of the 2026 paper |
| `paper.pdf` | Valid PDF 1.7; title/author metadata matches |
| `upstream-repo/` | Official repo, `HEAD` = `9c56e20d0789729d6e91a956ab15426ce4a85e72`; `hadsb/diffusion.py`, `runner_medical.py` etc. present |
| `PROVENANCE.md` | MICCAI 2026 (arXiv 2607.07401v1, Jul 2026); maps §2.1–§2.4 Eqs. 1–8 and §3 to pinned repo files and line ranges |

## 3. Anonymity and provenance-leak scan of `tasks/bme-326-miccai-heterogeneity-adaptive-diff/`
I ran a case-insensitive regex across all 13 files covering:
- local usernames and hosts: `zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared`
- domestic mirrors: `tuna|tsinghua|aliyun|ustc|hf-mirror|douban|huaweicloud`
- provenance terms: `arxiv|github|gitlab|doi|miccai|hadsb|schrödinger|2607.07401|xyw`, all 10 author names, the paper title and any `http(s)://`

**Result: 0 matches.** Task metadata is `author_name = "BME-Bench"`. The only retained notice is the required generic 2023 NVIDIA I2SB license.

## 4. Final outputs
`C-FINAL-DGX.json` written with `status: finalized`, `difficulty_label: sol62-medium-unsolved-0of1`, `score: 95`, `round: 0`, oracle 1.0, nop 0.0, `real_systems_verified: true`, `anonymity_clean: true`, `gpu_required: false`.
