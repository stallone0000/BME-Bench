#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ ! -s calibration2/development-2.log ]];do sleep 10;done
./run-final.sh development-1
./run-final.sh development-2
./run-final.sh continuous
