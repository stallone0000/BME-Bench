#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
a=$PWD/authoring/$id/r1
docker run --rm --network none --memory 4g --cpus 2 -v "$PWD/tasks/$id/tests:/tests:ro" -v "$a:/scripts:ro" bmebench-a-$id:r1 python3 /scripts/audit.py 582916 "$(cat "$a/unseen.seed")"
