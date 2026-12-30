#!/bin/bash
set -eu
id=bme-125-medicalimage-beyond-the-lumir-chal
b=$PWD/authoring/$id/b-controls/independent-v4
for c in "$@"; do
 src=$b/$c
 if [[ "$c" == archived ]]; then src=$b/../archived; fi
 mkdir -p "$b/$c-log"
 docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/tasks/$id/tests:/frozen:ro" -v "$src:/control:ro" -v "$b/$c-log:/logs/verifier" bmebench-b-$id:verify bash -c 'cp -r /frozen /tests; cp /control/*.py .; python3 -m compileall -q .; /tests/test.sh; chmod 755 /logs/verifier' >"$b/$c.txt" 2>&1
 tail -1 "$b/$c.txt"
done
