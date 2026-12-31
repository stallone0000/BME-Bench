# Reproduce the contact repair

Run `repair/recheck` from the parent authoring directory to rebuild the temporary image, execute all suites, refresh the named receipts and remove the image. Use `python3 -B repair/verify.py` to audit existing receipts without Docker. The two supplementary holdouts are recorded in reseed.py and stress.py. They only replace the seed field on the container copy. Audit the detailed metrics with `python3 -B repair/show.py`, which shows all results against the final limits including earlier trials.

The original verifier and contract are preserved as original_verifier.py and original-contract.md. The reports in this subdirectory describe the pre-repair state. The current handoff files are one level above. The historical r2 scripts refer to an earlier verifier and are superseded by repair/recheck.

The development-only scripts cache.py, score.py, compare.py, candidate.py and lock.py document the parameter study. They used the original development seeds only. The generated development arrays are disposable. Neither those arrays nor any diagnostic module is needed in the task or the Docker image. lock.py only operates on the original files and refuses to apply twice.
