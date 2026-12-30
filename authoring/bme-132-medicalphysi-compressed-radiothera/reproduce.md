## Audit and reproduction

Run from the benchmark root. The private audit compares the adapted split to the pinned upstream code on five-field and six-field cases. The CSR values, pointers, indices and both factors match exactly. Independent numerical loops recompute the six scores, row costs, volume integration and safety checks for 60 registered commands across the twelve development courses to 1e-12 absolute tolerance. Separate invalid submissions with prefix edits, NaN and an incorrect return shape each failed closed with reward 0.0. Evidence is stored under `r1-evidence/`. The public file digest list is in PUBLIC-HANDOFF.md. The previous B and C reports refer to Round 0.

```bash
set -euo pipefail
id=bme-132-medicalphysi-compressed-radiothera
a=authoring/$id
sha256sum -c "$a/r1-evidence/frozen.sha256"
python3 "$a/trace.py"
docker build -t "bmebench-a-$id:r1" "tasks/$id/environment"
docker image inspect "bmebench-a-$id:r1" --format '{{.Id}}' > "$a/r1-evidence/image.txt"
docker image inspect "bmebench-a-$id:r1" --format '{{.Os}}/{{.Architecture}} {{.Id}}' > "$a/r1-evidence/platform.txt"
bash "$a/replay.sh"
bash "$a/run.sh" devA devB fresh1 fresh2 holdout
bash "$a/run.sh" r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop r0_replanned mean_only
bash "$a/extra-checks.sh"
bash "$a/faults.sh"
python3 "$a/handoff.py"
python3 "$a/report.py"
docker rmi -f "bmebench-a-$id:r1" || true
```
