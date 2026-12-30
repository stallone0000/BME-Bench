#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
t="$here/../../../tasks/bme-111-ieeetmi-cross-distribution-diffusi"
for method in "$@"; do
  docker run --rm --network none --memory 4g --cpus 2 -v "$here:/private:ro" -v "$t/environment:/starter:ro" -v "$t/tests:/source:ro" -v "$t/solution:/reference:ro" bmebench-base-imaging-gpu:arm64 bash -ec '
    mkdir -p /workspace
    cp -r /source /tests
    cp /starter/* /workspace/
    case "$1" in
      nop) ;;
      previous) mkdir /old; cp /reference/{solve.sh,detector.py} /old/; cp /private/original.py /old/recover.py; bash /old/solve.sh ;;
      oracle) bash /reference/solve.sh ;;
      extended) sed "s/300,400,500,600/700,800,900,1100/" /private/archived.py > /workspace/leapCT.py ;;
      static) sed "s/JOINT=True/JOINT=False/" /private/strong.py > /workspace/leapCT.py ;;
      *) cp "/private/$1.py" /workspace/leapCT.py ;;
    esac
    /tests/test.sh
    cat /logs/verifier/reward.txt >&2
    cat /logs/verifier/results.json
  ' bash "$method" > "$here/$method.json" 2> "$here/$method.reward"
done
