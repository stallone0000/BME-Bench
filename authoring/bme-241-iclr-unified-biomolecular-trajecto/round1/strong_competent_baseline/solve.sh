#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def recover/,$d' interpolant_matcher.py
cat "$(dirname "$0")/method.py" >> interpolant_matcher.py
