#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p pilot
while ! grep -q '^1.0$' results/dev2.log; do sleep 2; done
bash check.sh dev3
