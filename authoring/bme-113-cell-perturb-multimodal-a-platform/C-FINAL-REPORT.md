# Role C final gate · bme-113-cell-perturb-multimodal-a-platform

**needs_a_repair** · Round 0 · sol62_medium_x1. Withhold the difficulty label and final score.

## Trial evidence

Trial `synth/harbor-jobs/bme-sol-bme-113-cell-perturb-mul-r0-a1-1798575848/bme-113-cell-perturb-multimodal__Zyq4aQ8` completed with null Harbor exception and reward 0.0. The Docker inspection and endpoint warnings in `trial.log` did not interrupt inference or execution. No causal infrastructure failure was evident. The 88 command events in `agent/codex.txt` represent 44 start/completion pairs. The solver edited both modules, passed smoke and measured errors on synthetic fields.

In `verifier/test-stdout.txt`, submitted `registration.py:179` calls `threadpool_limits(limits=2, user_api='blas')`. Installed `threadpoolctl.py:1566` opens `/proc/self/maps` and raises PermissionError under the Landlock policy in `tests/worker.py`. The first registration never returned. In `verifier/results.json`, compact reports worker exit and all 12 remaining entries are incomplete. Zero fields produced metrics. The solver's own dense-field misses cannot establish the held-out outcome.

`environment/CONTRACT.md:9` warns of restricted reads and runtime changes but leaves the procfs dependency implicit. Public smoke runs outside the policy. Role A should document the restriction and fixed thread settings, and provide a smoke check under equivalent isolation. Keep isolation intact. Recheck controls and run a fresh difficulty trial.

## Source and release checks

The [2025 Cell publication](https://pubmed.ncbi.nlm.nih.gov/40513557/) matches the DOI in PROVENANCE.md. Both local links resolve to the November 2024 preprint (177,763 characters and 77 PDF pages). The strict local 2025–2026 full-text requirement remains open. Archive the published version and update the section references. Paper line 842 identifies the checkout origin at commit `eaa0fd169ecbeb0fb98e01ccbb2c0eff4dded84b`. The crosswalk connects Fig S5A and Methods to registration, trace decoding and cell counting in the upstream processing package.

All 20 task files passed the provenance and private-identifier scan. Cell references describe the samples. No task symlinks. The task requests zero GPUs. Native control receipts under `synth/b-verify-jobs` confirm oracle 1.0 (13/13) and nop 0.0 (0/13).
