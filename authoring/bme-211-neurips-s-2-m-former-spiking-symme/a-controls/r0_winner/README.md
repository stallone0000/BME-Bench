# Archived winning receiver

The installation script copies circuit.py and receiver.py without modification. The replay file contains the file-writing portions of the six successful edit commands in agent/trajectory.json, in order. JS command-string escapes were decoded and temporary synthetic checks omitted. To reconstruct, copy the archived Round 0 environment into a temporary directory, run replay.sh there with Bash, and compare both files against this directory.

The private run wrapper supports `./run r0_winner old` with the archived driver and tests mounted read-only. The saved replay.json was obtained before that change. Compare via `python3 r1/replay_check.py` in the authoring directory. For Round 1 run `./run r0_winner` against the revised driver and workloads.
