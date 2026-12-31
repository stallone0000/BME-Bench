#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for suite in unseen dev; do
    folder=$PWD/unseen
    if [[ "$suite" == dev ]]; then folder=$(realpath "../../../../tasks/$(basename "$(realpath ../..)")/tests"); fi
    for n in 1 2; do
        ./run.sh oracle "$suite$n" "$folder"
        python3 verify.py "$suite$n"
    done
done
