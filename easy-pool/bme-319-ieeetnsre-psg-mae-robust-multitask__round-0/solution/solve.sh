#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def encode(/,$d' model/PSG_Encoder.py
cat "$(dirname "$0")/encoder.inc" >> model/PSG_Encoder.py
