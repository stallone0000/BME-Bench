
## Replay

Run from the benchmark root on the specified ARM64 host. The native wrapper replaces only the named oracle and nop job directories. The manual controls use the prescribed disposable image. The paired script mounts a private generator variant without modifying the frozen tests.

```bash
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build -t "bmebench-b-$id:verify" "tasks/$id/environment"
bash "$b/native.sh" oracle nop
bash "$b/run.sh" standalone-bypass static strong r0
bash "$b/paired-noise.sh"
bash "$b/probe-current.sh"
python3 "$b/summarize-current.py"
docker rmi -f "bmebench-b-$id:verify" || true
```

Native trial receipts are in synth/b-verify-jobs under the task-specific oracle and nop directories. Private measurements, source controls, paired-noise variant and diagnostic logs are in b-controls. The initial serial manifest is in b-blind.4XhoM0/serial.sha256. Headroom below is 100 × (1 − oracle mean / ceiling). Timing axes use ms, Wave and Cycle use mV, and Peak is a fraction. Values use full round-trip decimal precision except displayed headroom.
