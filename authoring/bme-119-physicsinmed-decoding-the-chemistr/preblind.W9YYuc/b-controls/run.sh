#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
task=$(realpath "$base/../../../tasks/bme-119-physicsinmed-decoding-the-chemistr")
mkdir -p "$base/$1"
docker run --rm --network none --memory=4g --cpus=2 -v "$task/environment:/starter:ro" -v "$task/tests:/frozen:ro" -v "$base:/controls:ro" -v "$base/$1:/logs/verifier" -w /workspace bmebench-base-physics-robotics:arm64 bash -ec '
cp -r /frozen /tests
cp /starter/* .
case "$1" in
nop) ;;
standalone-bypass) cp /controls/bypass.py bench.py; python3 -m py_compile bench.py ;;
static|strong)
sed -i "/^def advance(/,\$d" ode_functions_solver.py
cat /controls/forward.py >> ode_functions_solver.py
sed -i "/^class UnitCell:/,\$d" unit_cell.py
cat /controls/"$1".py >> unit_cell.py ;;
esac
/tests/test.sh
' bash "$1" > "$base/$1/output.log" 2>&1
