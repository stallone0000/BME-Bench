# Role C final adjudication

**Finalized · sol62-medium-unsolved-0of1 · round 0 · 98/100.** Retained the prior Role C score. No task or grader repair is indicated. CPU only.

## Native Harbor 0.28.0 evidence

Reviewed archived job `bme-sol-bme-109-physicsinmed-pro-r0-a1-1798577121`, trial `dkX6E4a`. The job completed with zero errors or retries, null trial exception and reward 0.0. The trial log and `agent/codex.txt` show GPT-6.2-sol medium compiling a native kernel on aarch64, running smoke and checking synthetic plans. Missing optional `rg` affected one inspection command. The solver recovered and finished without Harbor, Docker, proxy or rate-limit failures.

All 12 plans completed mechanical replay. I recomputed the ratios from `verifier/results.json` and the frozen limits in `tests/phantoms.py`. All four means passed the 0.94 ceiling. The public contract also requires every case ratio to be at most 1. Ten cases passed.

| Case | Failed loss | Observed | Ceiling |
|---|---|---:|---:|
| agile_gantry | Excess seconds | 34.215148 | 33.9 |
| full_catalogue | Cold | 0.033947 | 0.0303 |
| full_catalogue | Hot | 0.027744 | 0.0262 |

The chosen windows and trims missed disclosed limits under motion-dependent coverage and delivery scoring. The protected motion prefix matches the grader. Archived oracle `495QFMw` passed 12/12 for 1.0 and nop `ApjfUCJ` passed 0/12 for 0.0, both without exceptions.

## Grounding and anonymity

The [journal publication](https://iopscience.iop.org/article/10.1088/1361-6560/adad2d) appeared in *Physics in Medicine & Biology* 70(4), 045003, on 3 February 2025. The publication year determines eligibility. The local 22-page PDF and 67,199-character text are the October 2024 arXiv v1 full text. All three source symlinks resolve.

Section 2.5 links the official RaySearch delivery repository. Local origin and HEAD match `PROVENANCE.md` at `ea35d5a9d4775f5baceefe634615f8900c47e798`. The mapping distinguishes the ATOM.py motion engine and ATOM_from_RS.py timing conventions from benchmark adaptations of §§2.1–2.2, Eqs. 1–2 and §2.4. The separate OpenTPS selector is outside this repository.

Scanned all 14 task files and their paths, including tests and solution. No paper identifiers, author names, venue, URLs, domestic mirrors or listed personal and infrastructure identifiers were found.
