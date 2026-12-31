#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./run.sh oracle smoke
./run.sh nop nop
./run.sh standalone_bypass bypass
./run.sh decoupled_or_static static
./run.sh r1_winner archive
./run.sh strong_competent_baseline strong
python3 verify.py smoke nop bypass static archive strong
