#!/bin/bash
set -eu
cd "$(dirname "$0")"
./docker.sh "bash /$1/solve.sh; PYTHONPATH=/workspace:/tests python3 /private/bench.py $2 $3"
