#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/authoring/$id/a-controls/strong_competent_baseline:/solution:ro" -v "$PWD/authoring/$id/dev.py:/dev.py:ro" bmebench-a-$id:dev bash -c '/solution/run.sh && python3 /dev.py; cat /sys/fs/cgroup/memory.peak'
