# Replay provenance

The two patch files are the literal apply_patch inputs from the successful trial recorded in ../../HARBOR-SOL62M-R0.json. The two Python files apply their single hunks to the corresponding archived environment files. Neither patch contains template escapes or interpolation. No algorithm, dimensions or guards were changed. The outer r0_winner.sh installs those files as-is.

The archived run used the original public environment and archived tests. The new run uses the same files with the new public environment and tests. Compare ../../results/r1/r0_winner.archived.json with ../../results/r1/r0_winner.dev.json.
