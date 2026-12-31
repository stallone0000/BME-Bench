#!/bin/bash
set -eu
cd /workspace
for pair in costComputation:estimate solverSimulator:plan; do
    file=${pair%:*}.py
    sed -i '/^    # Begin editable section/,$ { /^    # Begin editable section/!d; }' "$file"
    cat "/solution/${pair#*:}.inc" >> "$file"
done
