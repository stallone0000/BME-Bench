#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def resolve(/,$d' utils_detector.py
sed -i '/^def review(/,$d' utils_feature.py
cat /solution/resolve.inc >> utils_detector.py
cat /solution/review.inc >> utils_feature.py
