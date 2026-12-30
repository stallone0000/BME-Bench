#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
cd "$a/../../tasks/$(basename "$a")"
digest=$(sha256sum environment/CONTRACT.md |cut -c1-8)
for id in "$@"; do
    seed=632019
    suite=/tests
    install="bash /controls/$id/solve.sh"
    case "$id" in
        dev*|fresh*) install="bash /solution/solve.sh; python3 smoke.py";;
    esac
    if [[ $id == fresh* ]]; then
        seed=$((16#$digest))
        suite=/tmp/validation
        install="cp -r /tests $suite; sed -i 's/^SEED = .*/SEED = $seed/' $suite/build_suite.py; $install"
    fi
    echo "Running $id seed $seed"
    bash "$a/run-r1.sh" "$id" "$install
        cd /workspace
        echo $seed > /logs/verifier/seed.txt
        start=\$(date +%s%N)
        bash $suite/test.sh
        echo \$(( (\$(date +%s%N)-start)/1000000 )) >/logs/verifier/wall_ms
        cat /logs/verifier/{reward.txt,wall_ms}
        test -s /logs/verifier/results.json"
done
