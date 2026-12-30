#!/bin/bash
set -eu
id=bme-105-nature-scalable-near-real-time-bay
dir="$PWD/authoring/$id/b-controls"
mkdir -p "$dir/$1/logs"
docker run --rm --network none --cpus=2 --memory=3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$dir/$1/logs:/logs/verifier" -v "${2:-$dir/$1/src}:/workspace:ro" bmebench-base-compbio-gpu:arm64 /tests/test.sh
