#!/bin/bash
set -eu
cd /workspace
base=$(dirname "$(realpath "$0")")
cat "$base/outlets.py" >> tracing_functions.py
cat "$base/inverse.py" >> assembly.py
