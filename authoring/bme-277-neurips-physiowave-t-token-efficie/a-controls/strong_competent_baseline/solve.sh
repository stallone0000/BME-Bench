#!/bin/bash
set -eu
cd /workspace
sed -i '/^    # BEGIN SUBMISSION/,$d' frontend.py
cat "$(dirname "$0")/decoder.py" >> frontend.py
