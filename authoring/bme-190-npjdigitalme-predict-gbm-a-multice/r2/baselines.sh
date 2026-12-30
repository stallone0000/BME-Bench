#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
for name in strong_competent_baseline decoupled_or_static nop standalone_bypass; do
    bash run2.sh "$name" "$name"
done
