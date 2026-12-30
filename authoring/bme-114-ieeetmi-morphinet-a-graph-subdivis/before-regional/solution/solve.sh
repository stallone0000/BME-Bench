#!/bin/bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
install -m 0644 "$src/networks.py" "$src/mesh_operations.py" /workspace/model/
