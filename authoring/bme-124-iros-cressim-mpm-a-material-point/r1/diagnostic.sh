#!/bin/bash
source "$(dirname "$0")/env.sh"
run_container -v "$here:/panels:ro" -v "$t/solution:/solution:ro" "$img" bash -ec '
    sh /solution/solve.sh
    ./smoke.sh
    python3 /panels/diagnostic.py
' | tee "$here/diagnostic.log"
