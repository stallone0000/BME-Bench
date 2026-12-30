#!/bin/bash
set -euo pipefail
cd /workspace
cp /solution/{mutate,hibf_util}.cpp src/
make
