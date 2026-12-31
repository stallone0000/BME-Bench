#!/bin/bash
set -eu
# Export a complete solver separately without installing its projection layer.
cp /workspace/utils_builder.py /workspace/standalone.py
sed -e 's/utils_builder.py/standalone.py/g' /controls/strong_competent_baseline.sh | bash
