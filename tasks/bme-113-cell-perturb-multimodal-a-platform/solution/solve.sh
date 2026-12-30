#!/bin/bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
cd /workspace/processing
sed -i '/^def imagestack_compute_registration/,$d' registration.py
sed -i '/^def extract_spot_traces(/,$d' spot_decoding.py
cat "$dir/alignment.py" >> registration.py
cat "$dir/extract.py" >> spot_decoding.py
