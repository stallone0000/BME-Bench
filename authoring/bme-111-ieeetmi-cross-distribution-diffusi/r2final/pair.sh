#!/bin/bash
set -eu
cd "$(dirname "$0")"
seed=
if [[ "$1" = fresh ]]; then seed=$(cat fresh-seed); fi
if [[ "$1" = unseen ]]; then seed=$(cat blind-seed); fi
for rep in 1 2; do bash run.sh oracle "$1$rep" "$seed"; done
