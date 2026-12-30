#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
t=$(realpath "../../tasks/${PWD##*/}")
for name in "$@";do
    tests="$PWD/repair/$name"
    if [[ $name == b ]];then tests="$t/tests";fi
    if [[ -f $tests/test.sh ]];then
        for i in 1 2; do
            label=final-$name$i
            repair/run.sh oracle "$label" "$tests" >"repair/$label.log" 2>&1
            grep 'verifier.*reward=' "repair/$label.log"
        done
    else
        label=final-$name
        repair/run.sh "$name" "$label" >"repair/$label.log" 2>&1
        grep 'verifier.*reward=' "repair/$label.log"
    fi
done
