#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
seed=$(cat r2/validation.seed)
./run.sh oracle "$seed" & f=$!
./run.sh oracle dev & d=$!
./run.sh r1_winner dev & win=$!
wait "$f" "$d"
./run.sh strong_competent_baseline dev & baseline=$!
./run.sh decoupled_or_static dev & dec=$!
./run.sh nop dev
./run.sh standalone_bypass dev
wait "$baseline" "$dec" "$win"
