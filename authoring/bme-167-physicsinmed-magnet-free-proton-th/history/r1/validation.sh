#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mode=$1
expected=0.0
test=/tests/test.sh
case "$mode" in
    dev[12]) install='bash /solution/solve.sh'; expected=1.0 ;;
    fresh[12])
        install='bash /solution/solve.sh
            cp -r /tests /tmp/fresh
            sed -i "s/default_rng(seed)/default_rng(seed + 51482053)/" /tmp/fresh/hidden_suite.py
            grep -q "default_rng(seed + 51482053)" /tmp/fresh/hidden_suite.py'
        expected=1.0
        test=/tmp/fresh/test.sh ;;
    r0_winner) install='bash /private/a-controls/r0_winner/install.sh' ;;
    nop|standalone_bypass|decoupled_or_static|strong_competent_baseline)
        install="bash /private/a-controls/$mode.sh" ;;
    *) echo "Unknown run $mode" >&2; exit 2 ;;
esac
mkdir -p results/r1
bash run.sh "$install
time bash $test >&2
cat /logs/verifier/results.json
echo reward \$(cat /logs/verifier/reward.txt) >&2
test \$(cat /logs/verifier/reward.txt) = $expected" \
    > "results/r1/$mode.json" 2> "results/r1/$mode.log"
head -3 "results/r1/$mode.log"
