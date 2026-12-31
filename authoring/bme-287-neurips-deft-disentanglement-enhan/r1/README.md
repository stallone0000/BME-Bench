# Private verification index

Start in the parent authoring directory. The frozen task is under the corresponding tasks directory. Results for Round 1 live in results/r1. The original Role A controls and prior reports are preserved under round0. Other numbered controls and reports outside r1 refer to the earlier review cycle.

* Use r1/build followed by r1/recheck for a clean reproduction. The scripts refresh the named evidence. The run wrapper applies CPU, thread, cgroup and offline settings. Remove the task image after verification.
* check_origin.py compares the six numbered write records and step43.py with the actual Harbor history. reconstruct replays them from the archived starter and compares against a-controls/r0_winner. old contains the archived scorer for archive-check.
* run-set executes the five controls or oracle using the task verifier. The fresh and repeat modes invoke sweep.py with alternate suite seeds. verify_runs.py checks their stored rewards, all observed margins, per-cohort determinism, failed regimes and measured timings.
* The supplementary numerical checks can be repeated with the command below.

```bash
./run bash -ec 'python3 smoke.py; bash /solution/solve.sh; python3 /devtools/physics.py; python3 /devtools/trace.py; python3 /devtools/tradeoff.py'
```

The development folder contains intermediate edits and calibration experiments. These predate the frozen task. The final task bytes are listed in results/r1/frozen.sha256.
