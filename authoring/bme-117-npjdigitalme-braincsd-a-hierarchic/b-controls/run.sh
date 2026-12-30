#!/bin/bash
set -eu
cd "$(dirname "$0")"
task=$(realpath ../../../tasks/bme-117-npjdigitalme-braincsd-a-hierarchic)
for control in "${@}"; do
    mkdir -p "$control/log"
    docker run --network none --rm --cpus 2 --memory 4g -v "$task/environment:/starter:ro" -v "$task/tests:/tests:ro" -v "$PWD:/controls:ro" -v "$PWD/$control/log:/logs/verifier" -w /workspace bmebench-base-neuro-signal:arm64 bash -ec '
    cp /starter/*.py .
    case "$1" in
      standalone-bypass) cp /controls/standalone.py acquisition.py ;;
      static|strong-competent-baseline)
        cp /controls/"$1".py Connect_gen.py
        cp /controls/static.py .
        cp /controls/refine.py Connect_gen_f.py ;;
      nop) ;;
      *) exit 2 ;;
    esac
    /tests/test.sh' bash "$control" >"$control/stdout" 2>&1
    echo "$control $(cat "$control/log/reward.txt")"
done
