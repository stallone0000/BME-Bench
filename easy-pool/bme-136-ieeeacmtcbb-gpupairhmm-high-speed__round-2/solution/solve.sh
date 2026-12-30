#!/bin/bash
set -euo pipefail
cd /workspace
python3 "$(dirname "$(realpath "$0")")/install.py"
