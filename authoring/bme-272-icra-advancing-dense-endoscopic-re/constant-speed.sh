#!/bin/bash
set -eu
cd "$(dirname "$0")"
task="../../tasks/$(basename "$PWD")"
dir=a-controls/strong_competent_baseline
for mod in tracking mapping; do
    sed '/^def track(/,$d; /^def update(/,$d' "$task/environment/$mod.py" > "$dir/$mod.py"
    cat "$task/solution/$mod.py" >> "$dir/$mod.py"
done
# Use a constant-velocity short-readout model. Leave full disparity and
# log-illumination, all six pose components and all map refinement passes.
sed -i 's/np.column_stack(\[v,v\*v\])/np.column_stack([v,np.zeros_like(v)])/g' "$dir"/{tracking,mapping}.py
