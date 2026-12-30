#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(realpath ..)
i=${a##*/}
docker build -t bmebench-a-$i:r2 ../../../tasks/$i/environment >"${1:-build.log}" 2>&1
