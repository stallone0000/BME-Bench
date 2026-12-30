#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/r1"
bash audit.sh
bash diag.sh independent.py | tee independent.log
