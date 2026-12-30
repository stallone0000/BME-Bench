#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
docker build --network none -t bmebench-a-$id:dev tasks/$id/environment
docker run --rm --network none --memory 3g --cpus 2 bmebench-a-$id:dev python3 smoke.py
