# Round 2 repair evidence

The current files are A-REPORT.md, A-STATUS.json, PROVENANCE.md and PUBLIC-HANDOFF.md. The independent B and C reports are historical audit inputs. The two defects in the B report prompted the current repair. The task tree contains the public workspace, solution and release verifier.

Use repair/ for the active evidence. before/ retains the original verifier, oracle, report and manifest. pilot/, variance/ and stress/ retain the calibration stages, each with three independent draws. v6 and stress6 retain the two development blocks scored independently. legacy6 contains a short regression on the older synthetic model. The release retains all original independent panels before scoring additional library conditions. freeze.sha256 covers the entire task. checked.log records workload sizes. The control sources are under a-controls and their results under repair/final.

Run build.sh from repair, then run.sh with an implementation name and a new output directory name. Use oracle for the solution. An optional third argument is the absolute path of a validation tests directory. All manual runs are offline and resource limited. The final release validation directory is unseen_tests. The matching primary and repeat receipts have the directory names without _tests and with suffix 2 for repeats. The archived jobs under harbor include the original and expanded native evaluations.

The older r2, r1 and archive scripts are superseded. Code generation and calibration scripts write task files and are unnecessary for verification.
