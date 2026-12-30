#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash run.sh "bash /solution/solve.sh; python3 /private/bench.py $2" > "$1oracle" &
bash run.sh "bash /private/base.sh strong_competent_baseline; python3 /private/bench.py $2" > "$1base" &
wait
cat "$1oracle" "$1base"
