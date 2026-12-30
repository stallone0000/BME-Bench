
## Reproduction

From the repository root, run the following commands for the controls. For the native pair use the prescribed Harbor command with the oracle and nop agents and the task-specific job names under `synth/b-verify-jobs`. The saved logs and raw case data in `b-controls` retain full precision. The report tables can be rebuilt with `python3 "$b/table.py"` after both native jobs complete.

```bash
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for mode in nop standalone-bypass naive strong-competent-baseline adaptive archived
do
  "$b/run.sh" "$mode"
done
"$b/probes.sh"
bash "$b/deadline.sh"
docker rmi -f bmebench-b-$id:verify || true
```

Additional probes for an exception, NaNs, stdout and a malformed estimate shape all returned zero and produced parseable failure records. The public task leaves networking at the Harbor default. No verifier code fetches external resources. Both trials completed normally.
