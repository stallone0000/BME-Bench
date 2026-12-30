#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
docker run --rm --network none --memory=4g --memory-swap=4g --cpus=2 -v "$PWD:/private:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" bmebench-a-$id:r1 bash -ec "$*"
