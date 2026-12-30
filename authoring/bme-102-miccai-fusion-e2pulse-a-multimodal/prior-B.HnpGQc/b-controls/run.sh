#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
tests="$base/../../../tasks/bme-102-miccai-fusion-e2pulse-a-multimodal/tests"
for mode in nop standalone-bypass static strong; do
  mkdir -p "$base/$mode"
  docker run --network none --cpus 2 --memory 4g --rm -v "$tests:/src:ro" -v "$base:/controls:ro" -v "$base/$mode:/save" b102-check bash -ec '
    cp -r /src /tests
    case "$1" in
      standalone-bypass) cp /controls/bypass.py predict.py; python3 -m py_compile predict.py ;;
      static|strong)
        sed -i "s/raise NotImplementedError/return extract(record)/" train_utils/data_loader.py
        sed -i "s/raise NotImplementedError/return reconstruct(measurements)/" train_utils/model_handler.py
        cp /controls/"$1".py solver.py
        echo "from solver import extract" >> train_utils/data_loader.py
        echo "from solver import reconstruct" >> train_utils/model_handler.py ;;
    esac
    /tests/test.sh
    cp /logs/verifier/* /save/
    cat /save/reward.txt' _ "$mode"
done
