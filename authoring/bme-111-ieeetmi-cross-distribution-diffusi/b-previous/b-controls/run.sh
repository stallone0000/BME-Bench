#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
t="$here/../../../tasks/bme-111-ieeetmi-cross-distribution-diffusi"
for method in "$@"; do
  docker run --rm --network none --cpus 2 -v "$here:/private:ro" -v "$t/environment:/starter:ro" -v "$t/tests:/source:ro" bmebench-base-imaging-gpu:arm64 bash -ec '
    mkdir -p /workspace
    cp -r /source /tests
    cp /starter/* /workspace/
    case "$1" in
      nop) ;;
      standalone-bypass) cp /private/bypass.py /workspace/leapCT.py ;;
      *) cp /private/solver.py /workspace/leapCT.py
         if [ "$1" = converged ]; then sed -i "s/300,400,500,600/700,800,900,1100/" /workspace/leapCT.py; fi
         if [ "$1" = static ]; then sed -i "s/JOINT=True/JOINT=False/" /workspace/leapCT.py; fi ;;
    esac
    /tests/test.sh
    cat /logs/verifier/results.json
  ' bash "$method" > "$here/$method.json"
done
