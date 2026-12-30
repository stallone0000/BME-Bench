## Reproduction

Run from the benchmark root. The native script replaces the two named Harbor job directories. Use the JSON files in `b-controls/blind1` for per-train metrics. The full native trial data live in `synth/b-verify-jobs` under the task ID with the corresponding agent suffix.

```bash
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls/blind1
sha256sum -c "$b/frozen"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for control in standalone naive strong archived crash nan malformed
do
    bash "$b/run.sh" "$control"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh" oracle nop
python3 "$b/summary.py"
python3 "$b/table.py"
```
