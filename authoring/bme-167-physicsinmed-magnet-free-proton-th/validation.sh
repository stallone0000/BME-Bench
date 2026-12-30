#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mode=$1
expected=0.0
test=/tests/test.sh
case "$mode" in
    dev[12]) install='bash /solution/solve.sh'; expected=1.0 ;;
    archive) export ARCHIVE=1; expected=1.0
        install='cp -r /archive/. /workspace/
        bash /private/a-controls/r1_winner/install.sh' ;;
    fresh[12]|regression|regression2|regression3) install='bash /solution/solve.sh'; expected=1.0
        offset=$(cat results/r2/fresh-offset)
        if [[ $mode == regression ]]; then offset=$(cat results/r2/preliminary/fresh-offset); fi
        if [[ $mode == regression2 ]]; then offset=$(cat results/r2/second/fresh-offset); fi
        if [[ $mode == regression3 ]]; then offset=$(cat results/r2/third/fresh-offset); fi
        install="$install
        cp -r /tests /tmp/fresh
        sed -i 's/^SEED_OFFSET = 0$/SEED_OFFSET = $offset/' /tmp/fresh/hidden_cases.py
        grep -q '^SEED_OFFSET = $offset$' /tmp/fresh/hidden_cases.py"
        test=/tmp/fresh/test.sh ;;
    r1_winner) install='bash /private/a-controls/r1_winner/install.sh' ;;
    nop|standalone_bypass|decoupled_or_static|strong_competent_baseline)
        install="bash /private/a-controls/$mode.sh" ;;
    *) echo "Unknown run $mode" >&2; exit 2 ;;
esac
mkdir -p results/r2
bash run.sh "$install
time bash $test >&2
cat /logs/verifier/results.json
echo reward \$(cat /logs/verifier/reward.txt) >&2
test \$(cat /logs/verifier/reward.txt) = $expected" \
    > "results/r2/$mode.json" 2> "results/r2/$mode.log"
head -3 "results/r2/$mode.log"
