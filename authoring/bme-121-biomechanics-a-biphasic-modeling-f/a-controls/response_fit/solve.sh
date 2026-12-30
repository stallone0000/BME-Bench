#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(readlink -f "$0")")
cp "$here/NewtonSolver.cpp" src/NewtonSolver/
cp "$here/fit.py" .
