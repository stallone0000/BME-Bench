# Recovered Round 0 submission

Both files include the immutable source prefixes. The private r1/recover.py script replays the two original code blocks and four source patches from the recorded terminal session onto the archived sources. No algorithm, dimension or output adaptation is needed. The driver supplies extra partition information that this version ignores.

Use r1/replay.sh for the archived task and r1/run.sh r0_winner for the current task. The original replay and the new runs are in r1/replay.json, r1/r0_winner.json and r1/r0_winner_locked.json. The diagnostic script separately splits regime 4 for accuracy measurement after an official timeout.
