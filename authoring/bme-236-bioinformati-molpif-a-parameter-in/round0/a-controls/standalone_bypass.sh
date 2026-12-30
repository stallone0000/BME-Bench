#!/bin/bash
set -eu
cp /private/a-controls/{standalone.py,exact.cpp,exact.py} /workspace/
cd /workspace
g++ -O3 -fPIC -shared exact.cpp -o sum.so
