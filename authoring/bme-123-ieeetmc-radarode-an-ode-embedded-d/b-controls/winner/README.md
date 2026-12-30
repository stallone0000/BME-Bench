# Original submission

The two files in nets are the exact edits recovered from the trajectory. solve.sh copies both into the workspace. No adapter, new arguments or state wrappers are used. The replay script contains just the source-editing commands in launch order from the original execution log. Run it with bash in an empty scratch directory containing a copy of the archived environment/nets, then verify the files with files.sha256. The original log is identified in A-REPORT.md. The archived scorer reproduced all 174 checks exactly, as recorded in r1/replay/proof.log.
