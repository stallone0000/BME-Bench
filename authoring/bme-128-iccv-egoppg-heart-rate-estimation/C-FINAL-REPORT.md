# Final DGX adjudication

**Finalized · sol62-medium-unsolved-0of1 · round 0.** Retained the prior Role C quality score of 96/100. No task or grader repair is warranted.

## Execution and decision

Reviewed the Harbor 0.28.0 trial under `synth/harbor-jobs/bme-sol-bme-128-iccv-egoppg-hear-r0-a1-1798578937/bme-128-iccv-egoppg-heart-rate-e__64ZaS8T`. The result records a valid 0.0 reward and no exception. In `agent/codex.txt`, GPT-6.2-sol medium completed 33 shell commands, including edits to both modules, motion experiments, smoke testing and repeatability checks at both sampling rates. The log contains 66 command start and completion events. An optional Docker image inspection returned 1 and one listing command lacked `rg`. Execution continued normally with no Harbor, container or proxy interruption.

The verifier finished in 288.78 s with 645,750,784 peak bytes. **166/167 checks passed.** Recomputing all regime and pooled means from the 96 records in `verifier/results.json` confirmed the only failure. Residual acceleration coupling in `lag/Motion` averaged 0.02572672879913115 against 0.025. Pooled Motion passed at 0.015652277377909182 against 0.01615. The contract explicitly covers delays up to 150 ms, the ±200 ms shift search and mandatory per-regime ceilings. The capture generator and scoring code implement those rules. Both repeats passed.

The same task checksum held for the solver, oracle trial `Ujzbabb` and nop trial `gSBVeVo`. The oracle earned 1.0 with 167/167 checks and lag Motion of 0.021205. Nop earned 0.0 for unchanged modules. The task uses two CPU cores and zero GPUs.

## Source and anonymity

All three cache links resolve. The 16-page PDF and 68,242-character text match the ICCV 2025 paper identified in the official eth-siplab/egoppg README. The clean checkout matches the PROVENANCE.md pin `5bb8437a13bfa4ee8ced89126dec66db4c40f4c0`. The mapping distinguishes the synthetic optical model derived from §5.1 Eqs. 1–2 from the adapted frame differences, IMU attention and spatial gating in §5.2 Eqs. 3–4 (`preprocessing/preprocessing_helper.py`, `ml/models/PulseFormer.py`) and waveform processing in §§5.3 and 7.1 (`evaluation/post_process.py`).

All 15 files and relative paths inside the task passed the source and identity scan, including tests and solution. No title, author, venue, DOI, URL, mirror or specified local identifier was found. The enclosing benchmark ID contains venue and project tokens. The Dockerfile copies only Python files and the contract into /workspace.
