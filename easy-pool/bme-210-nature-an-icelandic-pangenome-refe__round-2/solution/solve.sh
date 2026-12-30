#!/bin/bash
set -eu
cd /workspace/src
for spec in sequence_utils:ends alignment_utils:infer; do
    file=${spec%:*}.cpp
    sed -i '/^#include "kernel.hpp"/,$d' "$file"
    cat "/solution/${spec#*:}.inc" >> "$file"
done
