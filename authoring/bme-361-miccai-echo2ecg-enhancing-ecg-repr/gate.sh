#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
for label in "$@"; do
    testcmd=/tests/test.sh
    case "$label" in
        fresh*) setup='/solution/solve.sh'
          testcmd="sed 's/verify(310572)/verify(96051374)/' /tests/check.py >/tmp/fresh.py; sed 's|/tests/check.py|/tmp/fresh.py|' /tests/test.sh >/tmp/test.sh; PYTHONPATH=/tests bash /tmp/test.sh";;
        dev*) setup='/solution/solve.sh';;
        smoke) ./run.sh 'python3 smoke.py; /solution/solve.sh; python3 smoke.py' >evidence/smoke.log 2>&1; continue;;
        *) setup="bash /controls/$label.sh";;
    esac
    echo "$label"
    time ./run.sh "$setup; $testcmd; echo reward \$(cat /logs/verifier/reward.txt)" >"evidence/$label.log" 2>&1
    tail -6 "evidence/$label.log"
done
