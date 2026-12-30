#!/bin/bash
set -eu
id=bme-130-nature-human-de-novo-mutation-rate
t=tasks/$id
b=authoring/$id/b-controls
tag=bmebench-b-$id:verify
docker build -t "$tag" "$t/environment"
for mode in nop standalone-bypass static strong joint; do
docker run --rm --network none --memory 4g --cpus 2 -v "$PWD/$t/tests:/hidden:ro" -v "$PWD/$b:/private:ro" "$tag" bash /private/control.sh "$mode" > "$b/$mode.log"
head -1 "$b/$mode.log"
done
