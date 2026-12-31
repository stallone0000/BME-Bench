# Winning calibration, Round 0

The recorded trial was `bme-sol-bme-288-magneticreso-fas-r0-a1-1798712494/bme-288-magneticreso-fast-recons__pikKa9S`. The two submitted source files were recovered from the completed command events in `agent/codex.txt`. No final workspace snapshot was present. The private copy is in `../../r1/codex.txt`. The replay contains all file-writing heredocs, in order, from items 9, 11, 23, 34, 36, 40, 48 and 50. Diagnostic scripts and removal of bytecode caches are omitted.

`verify_replay` rebuilds the two modules from the archived starter and compares bytes. The Round 1 control simply copies the recovered modules into the scanner workspace. No calibration logic, thresholds or inputs are adapted.
