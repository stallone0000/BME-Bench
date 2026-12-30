# Round 1 validation records

Use `final/` for the signed-off runs. The numeric reward follows the JSON in each scored log. The final integer is the cgroup peak in bytes. Each report contains separate structural, per-shift and pooled checks. Run `python3 -B verify_runs.py` from the parent directory for the offline audit or `./reproduce` for a full Docker rerun.

The archived trial supplied a trajectory, so the winner was recovered from its file edits. `final/replay.log` uses the archived scorer. `final/r0_winner.log` uses the new scorer with the same Python files. `final/correction.log` replays the seed offset that exposed a one-sample timing error early in development.

Other directories contain development evidence. `calibration/` uses the original active difference RMS. `absolute/` records the intermediate active MAE and gap RMS and includes clean-shift scale measurements for an independent arithmetic check. `pilots/` contains earlier diagnostics and archived source fragments. Only `final/` is used for sign-off. Pre-repair files are retained for comparison.
