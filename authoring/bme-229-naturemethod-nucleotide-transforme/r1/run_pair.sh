#!/bin/bash
set -eu
cd "$(dirname "$0")"
./run.sh dev_b /solution/solve.sh &
dev=$!
./run.sh val_b /solution/solve.sh validation &
val=$!
wait "$dev"
wait "$val"
