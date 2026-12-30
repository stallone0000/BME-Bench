#!/bin/bash
set -eu
id=bme-132-medicalphysi-compressed-radiothera
b=authoring/$id/b-controls
for name; do
docker run --rm --cpus=2 --memory=3g --network none -v "$PWD/$b:/ctrl:ro" -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$PWD/tasks/$id/solution:/sol:ro" bmebench-b-$id:verify bash /ctrl/control.sh "$name" >"$b/$name.log"
tail -22 "$b/$name.log"
done
