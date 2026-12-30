#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while test -n "$(docker ps --filter name=sql-239- --format '{{.Names}}')"; do sleep 3; done
date -u >timing/start
./run.sh oracle unseen_solo "$PWD/validation/tests"
date -u >>timing/start
./run.sh oracle dev_solo
date -u >>timing/start
