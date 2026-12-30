## Reproduction

Run from the repository root. The private generator source is in `$b/generate.py`. To regenerate without overwriting the frozen inputs, run it in the base image with the private reference directory mounted under /gen and an empty directory mounted at /out. The saved reference binary can be rebuilt with the supplied build.sh in /gen/ref. The two native jobs are under synth/b-verify-jobs with the task ID and agent suffix. Prior job directories were moved aside because automatic approval rejected recursive forced deletion.

```bash
id=bme-124-iros-cressim-mpm-a-material-point
t=tasks/$id
b=authoring/$id/b-controls/blind3
(cd "$t/tests" && sha256sum -c "../../../$b/frozen.sha256")
python3 "$b/audit.py" "$t/tests"
docker build -t "bmebench-b-$id:verify" "$t/environment"
for c in nop bypass static archived strong; do bash "$b/control.sh" "$c"; done
bash "$b/cauchy.sh" cauchy
bash "$b/negative.sh"
bash "$b/measure.sh"
bash "$b/original.sh" strong
bash "$b/original-cauchy.sh" cauchy
docker rmi -f "bmebench-b-$id:verify" || true
python3 "$b/report.py"
```
