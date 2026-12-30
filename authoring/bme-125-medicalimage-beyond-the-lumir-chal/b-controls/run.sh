#!/bin/bash
set -eu
id=bme-125-medicalimage-beyond-the-lumir-chal
b=$PWD/authoring/$id/b-controls
mkdir -p "$b/$1-log"
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/source:ro" -v "$b/$1:/candidate:ro" -v "$b/$1-log:/logs/verifier" bmebench-b-$id:verify bash -c 'cp -r /source /tests; cp -r /candidate/. /workspace/; chmod -R a+rX /workspace; bash /tests/test.sh; chmod 755 /logs/verifier'
