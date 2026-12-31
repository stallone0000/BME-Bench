#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./run.sh strong_competent_baseline strong
./run.sh standalone_bypass bypass
./run.sh decoupled_or_static static
./run.sh r1_winner archive
./run.sh nop nop
./run.sh oracle smoke
