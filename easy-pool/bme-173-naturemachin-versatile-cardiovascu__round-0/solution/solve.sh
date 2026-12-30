#!/bin/bash
set -eu
cd /workspace
source_dir=$(dirname "$(realpath "$0")")
sed -i '/^    def generate(/,$d' engine.py
cat "$source_dir/sampler.inc" >> engine.py
cp "$source_dir/telemetry.py" .
