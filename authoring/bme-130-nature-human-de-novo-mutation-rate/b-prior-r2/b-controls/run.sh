#!/bin/bash
set -eu
id=bme-130-nature-human-de-novo-mutation-rate
b=$PWD/authoring/$id/b-controls
mkdir -p "$b/$1-logs"
docker run --rm --cpus 2 --memory 3g --network none -v "$PWD/tasks/$id/tests:/source:ro" -v "$b/$1:/workspace:ro" -v "$b/$1-logs:/logs" bmebench-b-$id:verify bash -c 'cp -r /source /tests; /tests/test.sh'
