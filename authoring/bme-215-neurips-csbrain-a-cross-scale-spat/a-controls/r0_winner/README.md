# Archived winner replay

The two candidate modules come from the winning trial ending in __tmvAfxu. The saved session JSONL supplied the successful file-writing commands at zero-based lines 41, 97, 152, 182, 231, 347, 356, 377 and 417. The earlier attempt at line 23 failed because the image has no python alias. Only file writes were replayed. The temporary simulation and process-management commands were excluded.

In an empty temporary directory copy the archived environment/recorder.py and run bash against replay.sh there. Compare both produced modules to the SHA-256 entries in proof.txt. The final cat of recovery.py in the trajectory (line 413) independently verifies the reconstructed pre-final contents. The five recorder.py grep results at that point also match. solve.sh installs these unchanged files into each evaluation container.
