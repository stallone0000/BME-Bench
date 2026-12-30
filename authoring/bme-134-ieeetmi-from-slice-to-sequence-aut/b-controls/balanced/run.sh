#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
t=$PWD/tasks/$id
cd authoring/$id/b-controls/balanced
image=bmebench-b-$id:verify
docker build -t "$image" "$t/environment"
for name in preferred strong static bypass; do
  mkdir -p "$name/logs"
  src=$name
  if [ "$name" = strong ]; then src=preferred; fi
  cp -rT "../independent/$src/code" "$name/code"
  if [ "$name" = strong ]; then sed -i '/^    size=.3/r motion.py' "$name/code/evaluation_hook.py"; fi
  docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/$name/code:/workspace:ro" -v "$PWD/$name/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh > "$name/run.log" 2>&1 &
done
wait
cat */run.log
