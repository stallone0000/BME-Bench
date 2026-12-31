#!/bin/bash
set -eu
sed -i '/^    def refine/,$d' /workspace/networks.py
cat "$(dirname "$0")/refine.py" >> /workspace/networks.py
