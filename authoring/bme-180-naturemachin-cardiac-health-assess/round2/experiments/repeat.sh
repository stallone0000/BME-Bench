#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ ! -s strong_competent_baseline.log ]];do sleep 5;done
./run-final.sh confirmation-1
./run-final.sh confirmation-2
./audit.sh >audit.log 2>&1
