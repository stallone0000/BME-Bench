# Recovery and replay

The Harbor trial is bme-sol-bme-234-nucleicacids-con-r0-a1-1798638465, suffix koREJam. The original solution was recorded in agent/sessions/2026/12/30/rollout-2026-12-30T13-47-52-01a2c735-064e-7720-9c76-8de859e23356.jsonl. recover.py takes that path as its only argument and emits edits.sh. It removes unrelated stress jobs, shell probes, temporary backups, and intermediate compilations.

Run edits.sh only in a fresh directory with copies of features.py and labels.py from the archived Round 0 environment. The resulting four sources must match the checksums here. install.sh uses these recovered sources verbatim, compiling the shared object inside the evaluation image. No adapter changes the order or content of outputs.

The private replay-replay run restores the archived starter and grader. The r0_winner-frozen run uses the Round 1 starter and grader. See ../../r1/summary.py for the comparison to the original artifact. The source license accompanies the recovered files.
