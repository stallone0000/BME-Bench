#!/bin/sh
set -eu
solution_dir=$(cd "$(dirname "$0")" && pwd)
cd /workspace
cp "$solution_dir/runSim.hpp" "$solution_dir/evaluateModel.py" .
sh build.sh
