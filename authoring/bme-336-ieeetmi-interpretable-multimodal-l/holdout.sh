#!/bin/bash
set -eu
cd "$(dirname "$0")"
while [ ! -s logs/recheck.txt ]; do sleep 5; done
./run.sh oracle recheck2 65973
