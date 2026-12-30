# Winner replay

The submitted source is recovered from the recorded agent tool calls in trajectory.json from job bme-sol-bme-223-naturecommun-cel-r0-a1-1798629132, trial bme-223-naturecommun-cell-cycle__cnERxa7. Run recover.py with that file as its sole argument in an empty directory. It extracts heredocs 10, 11, 12 and applies the two edits in steps 30 and 38. SHA-256 of genome.cpp is 98234992ee115d69b7de96089fe81d69daedcf3be9fc1254bbd2b53451b25f77.

From the authoring directory, replay.sh verifies the original source on the archived environment and grader. The r0_raw control uses that same translation unit on Round 1. The r0_winner control changes only the entry point name via a preprocessing alias, then appends expand.inc. This preserves every first-division and early phase marginal. It distributes mass over later legal outcomes using the stated conditional priors, so all rows are valid and the grader measures predictive losses.
