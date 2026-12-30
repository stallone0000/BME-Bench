#!/bin/bash
set -eu
a=$(dirname "$(dirname "$(realpath "$0")")")
bash "$a/pilot/dev.sh" /solution/solve.sh 50 > "$a/results/recheck"
