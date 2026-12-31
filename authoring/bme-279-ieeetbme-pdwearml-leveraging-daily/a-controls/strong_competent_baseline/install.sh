#!/bin/bash
set -eu
base=$(dirname "$(realpath "$0")")
cd /workspace
if ! grep -q '^def _window_features' utils_watch.py; then
    sed -i 's/^def featureExtract(/def _window_features(/' utils_watch.py
    cat "$base/separation.py" >> utils_watch.py
fi
sed -i '/^    def reconstruct/,$d' activity_combination_loader.py
sed "s/^/    /" "$base/fusion.py" >> activity_combination_loader.py
