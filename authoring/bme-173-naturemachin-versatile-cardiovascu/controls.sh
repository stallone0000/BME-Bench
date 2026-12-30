#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in "$@"; do
    case "$name" in
    dev*|fresh*) bash check.sh oracle "${name%[12]}" > "logs/$name.log" 2>&1;;
    *) bash check.sh "$name" > "logs/$name.log" 2>&1;;
    esac
    grep 'SUMMARY:' "logs/$name.log"
done
