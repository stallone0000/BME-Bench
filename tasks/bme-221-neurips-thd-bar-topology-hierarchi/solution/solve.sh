#!/bin/bash
set -eu
cd /workspace
sed -i '/^    # Editable streaming encoder/q' model/norm_ms_quantizer.py
cat "$(dirname "$(realpath "$0")")/encoder.inc" >> model/norm_ms_quantizer.py
