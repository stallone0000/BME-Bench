# Archived winning submission

The original Harbor trial ends in LqXnpSj. See HARBOR-SOL62M-R0.json for its location. The trace in agent/codex.txt records the shell actions. edits.sh contains the method-writing commands in order, including the integer cast applied before a failed test, the pad fix, both codec search changes and the final combined patch. Temporary scratch paths are relative and test-only commands are omitted. Replay with bash -e in a scratch directory containing the two archived starter modules. The r1/replay directory holds the result of this procedure. The two .inc files are verbatim regions extracted from these results. The common solve.sh reinstalls just these methods in Docker.

| File | SHA-256 after replay |
| --- | --- |
| spatial.py | 89400c3a40c919d618b43845b91b2df91a7c72df001e448f14bc265f33e39918 |
| codec.py | 7fea9666dabc425e2c5322fc10f6c6eddd4e6c8ebb9323c7ae9c3c4081058953 |

The private first.json is an archived one-record sanity run with the old scorer, including the repeated probes. The full Round 0 success is recorded in the original trial. The new evaluator receives exactly the same two replayed modules. See r1/r0_winner.log and r1/r0_winner.json.
