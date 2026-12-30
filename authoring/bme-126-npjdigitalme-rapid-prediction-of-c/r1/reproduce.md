## Reproduction

Run `./run-gate.sh` from this authoring directory. It checks the source
manifest, builds the one approved image, runs both primary suites twice
and five private controls, executes both audits, checks the repeat
records and removes the image. The verifier emits 46 records, including
an execution check, 40 hearts, four worst-case rows and one pooled row.
A negative control can pass execution while earning reward zero.

Use `bash r1/gate.sh blind holdout2 unseen` while the same image exists
to reproduce the supplementary challenges. Each run directory under r1
contains a reward file, JSON records and a runner log. The archived task
and earlier B and C reports concern Round 0. Role B should freeze and
review the current files independently.
