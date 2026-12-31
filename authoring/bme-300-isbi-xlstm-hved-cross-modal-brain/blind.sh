#!/bin/bash
set -eu
cd "$(dirname "$0")"
for j in 1 2; do
    ./run.sh blind 4729061 >results/blind$j.log
    tail -6 results/blind$j.log
done
