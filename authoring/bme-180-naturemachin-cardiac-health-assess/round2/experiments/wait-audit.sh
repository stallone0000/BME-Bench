#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ ! -s confirmation-1.log ]];do sleep 10;done
./audit.sh > audit.log 2>&1
./run-final.sh nop
./run-final.sh decoupled_or_static
