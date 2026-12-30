#!/bin/bash
set -eu
cd /workspace
cp /solution/encoder.py models/replay.py
sed '/^    def move(/,$d' /solution/sampler.py > dataset/replay.py
cat /controls/strong_competent_baseline/search.py >> dataset/replay.py
