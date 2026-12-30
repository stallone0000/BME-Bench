# Trial replay

The Harbor artifact manifest lists only the logs. The workspace itself was absent. In an empty directory copy the archived Round 1 environment/backbone.py, then run replay.py with the trial directory from HARBOR-SOL62M-R1.json. This replays the source-writing parts of items 15, 20, 30, 39, 50, 52, 59, 61, 69, 86, 94 and 103 in agent/codex.txt. Item 15 finished writing both sources before the missing timing executable failed. Item 86 created an experimental copy, promoted in item 94. Temporary paths are localized. Item 67 is a byte comparison with the source printout at that point.

The two Python files installed for grading are backbone.py and eeg_receiver.py. The archived replay and new development runs use identical copies, without adapters. Compare the file digests in round-2/r1_winner-archived-1/gate.log and round-2/r1_winner-dev-1/gate.log. The archived replay matches the recorded pooled errors, worst-recording errors and maximum period ratios exactly.
