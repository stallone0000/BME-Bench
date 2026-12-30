#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
id=${PWD##*/}
task=$(realpath "../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 4g -v "$task:/task:ro" -v "$PWD/r1:/aux" -v "$PWD/a-controls:/controls:ro" -e PYTHONPATH=/workspace:/task/tests bmebench-a-$id:r1 bash -ec '
 /task/solution/solve.sh
 if [[ $1 == build ]]; then
   ./build.sh &
   g++ -std=c++17 -O3 -DNDEBUG -fPIC -shared -Isrc -I/usr/include/eigen3 src/System/StateVector.cpp /task/tests/ref.cpp bridge.cpp /task/tests/check.cpp -o /aux/ref.so
   wait
   cp libwall.so /aux/
 else
   cp /aux/libwall.so .
   if [[ $1 == audit ]]; then python3 -u /aux/audit.py; exit; fi
   python3 -u /aux/probe.py "$@"
 fi' bash "$@"
