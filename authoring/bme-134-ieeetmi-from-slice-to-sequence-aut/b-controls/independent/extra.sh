#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
t=$PWD/tasks/$id
cd authoring/$id/b-controls/independent
image=bmebench-b-$id:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
docker run --rm --network none -v "$PWD/audit.py:/tests/audit_local.py:ro" -v "$t/tests:/suite:ro" -e PYTHONPATH=/suite "$image" python3 /tests/audit_local.py
for kind in old-oracle repeat; do
 mkdir -p "$kind/logs" "$kind/code"
 cp "$t"/environment/*.py "$kind/code/"
 src=../../revision/old/solution
 if [ "$kind" = repeat ]; then src="$t/solution"; fi
 for m in decoder evaluation_hook; do
   sed -i '/# === EDIT BELOW ===/q' "$kind/code/$m.py"
   cat "$src/$m.py" >> "$kind/code/$m.py"
 done
 docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/$kind/code:/workspace:ro" -v "$PWD/$kind/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh
 tail -7 "$kind/logs/verifier/results.json"
done
