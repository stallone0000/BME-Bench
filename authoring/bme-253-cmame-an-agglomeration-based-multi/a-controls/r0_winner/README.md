# Reconstruction record

The original run exported a trajectory and session log, without a workspace snapshot. Run `python3 restore.py` here to reapply the source edits to the original starter. The script reads the archived session with zero-based record indices. It extracts the first complete estimator here-document, applies the nine subsequent Python source transformations and three patch operations in chronological order, and omits timing, smoke and diagnostic commands. No numerical changes or argument adapters are needed.

`solve.sh` installs the two restored files from the read-only mount used by the private replay. Compare `../../r1/archive.log` and `../../r1/r0_winner.log` for the file hashes and the two grades. The archived reference results are in the original trial's verifier directory.
