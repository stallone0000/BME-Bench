#!/bin/bash
set -eu
cd /workspace
src="$(dirname "$(realpath "$0")")"
sed -i '/^    def encode(/,$d' models/self_attention.py
cat "$src/encoder" >> models/self_attention.py
sed -i '/^    def readout(/,$d' models/model.py
cat "$src/readout" >> models/model.py
