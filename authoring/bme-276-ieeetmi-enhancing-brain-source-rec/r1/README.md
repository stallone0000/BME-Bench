# Round 1 private verification

Run from this directory. The build uses the task environment only. Each run creates a new directory for the grader receipts, so use an unused output name.

```bash
./run build
./trace
./run smoke smoke-new
./run oracle dev-new
./run oracle validation-new "$PWD/final/validation-tests"
for ctrl in r0_winner strong_competent_baseline joint_pca decoupled_or_static standalone_bypass nop
do
    ./run "$ctrl" "new-$ctrl"
done
./run r0_winner positive-new "$PWD/positive-tests"
docker rmi -f bmebench-a-bme-276-ieeetmi-enhancing-brain-source-rec:r1 || true
```

The single-session positive test uses the original grader with the list restricted to the first session. Its repeat check remains active. Compare the session metrics with the original archived results in `harbor-r0.json`. This test checks replay fidelity only.

The authoritative receipts are in `final/`. Earlier runs outside that directory are retained for traceability. `pilot` and `cal1` used an early oracle. `v2dev` and `v2cal` used the final algorithm with provisional ceilings. The first freeze and its validation exposed excess slack on one axis. `final/freeze.sha256` records the subsequent freeze before the final validation draw. `python3 evidence.py` checks the receipts, recomputes the locks from the session values, compares the repeat runs, verifies control failure modes and writes `final/evidence.json`. The test assets and reports are private.
