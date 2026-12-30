#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash final-checks.sh >repair-final.log 2>&1
