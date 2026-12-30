#!/bin/bash
id=bme-130-nature-human-de-novo-mutation-rate
b=$PWD/authoring/$id/b-controls
for part in 0 1; do
docker run --rm --network none --cpus 1 --memory 1g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$b/diagnostic.py:/diagnostic.py:ro" bmebench-b-$id:verify bash -c "bash /solution/solve.sh && python3 /diagnostic.py $part" > "$b/diag-$part.log" &
done
wait
