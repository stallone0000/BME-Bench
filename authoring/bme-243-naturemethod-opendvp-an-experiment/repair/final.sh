#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p repair/final
run_case(){
    ./run.sh "$1" "$2" > "repair/final/$3.json" 2>"repair/final/$3.log"
    python3 repair/display.py "repair/final/$3.json"
}
case "$1" in
oracle)
    for rep in 1 2; do run_case oracle "$(cat repair/offset)" stress$rep; done
    for rep in 1 2; do run_case oracle 0 dev$rep; done
    ;;
controls)
    for c in nop standalone_bypass decoupled_or_static strong_competent_baseline; do run_case "$c" 0 "$c"; done
    ;;
esac
