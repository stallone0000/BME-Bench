#!/bin/bash
set -eu
cd /workspace
case "$1" in
nop) : ;;
standalone_bypass)
    # An independent entry point with its own source copy and no package imports.
    cat sfs/operators.py /solution/migration.py /solution/lift.py /private/a-controls/standalone_bypass.py > standalone.py
    python3 -B standalone.py
    ;;
decoupled_or_static|strong_competent_baseline)
    cp /solution/migration.py sfs/
    cp "/private/a-controls/$1.py" sfs/lift.py
    python3 -B smoke.py
    ;;
*) exit 1 ;;
esac
