#!/bin/bash
set -eu
cd /workspace
base=$(dirname "$(realpath "$0")")
sed -i '/^def advance(/,$d' ode_functions_solver.py
cat "$base/spans.py" >> ode_functions_solver.py
sed -i '/^class UnitCell:/,$d' unit_cell.py
cat "$base/inverse.py" >> unit_cell.py
