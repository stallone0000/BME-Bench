# Calibration notes

Only the final task tree should be used for evaluation. This directory retains working copies from the pilot. The editing scripts record one-off changes to earlier versions and should not be applied to the current task.

* pilot and pilot_r0 used 72 clips per regime and the old provisional limits. v1.py used separate clocks and a dense inverse transmission estimate, dropping delayed packets.
* v2 and v2cal used 72 clips per regime with the same provisional limits. v2.py profiles the distal lag and reassociates delayed packets. It suppressed rapid motion too heavily.
* v3 and v3cal used the selected tracker and 108 clips per regime with the provisional limits. locks.py records the final calibration of both sets of ceilings. These logs are kept separately from the four release receipts in r1-results.
* Only dev, dev_repeat, fresh, fresh_repeat and the five named control folders are release results. archived_replay uses the old tests to verify the recovery of the prior winner. r0-private retains the historical controls and authoring scripts.
