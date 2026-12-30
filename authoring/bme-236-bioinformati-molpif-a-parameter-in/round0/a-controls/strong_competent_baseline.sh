#!/bin/bash
set -eu
cd /workspace/core/models
cp /private/a-controls/{exact.cpp,exact.py} .
cp /private/a-controls/strong_competent_baseline.py reduce.py
sed -i '/^    def interdependency_modeling/,$d' model.py
cat /private/a-controls/head.inc >> model.py
g++ -O3 -shared -fPIC exact.cpp -o sum.so
