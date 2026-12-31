#!/bin/bash
# Run named private controls or the reference suite with the frozen R1 configuration.
set -euo pipefail
cd "$(dirname "$0")"
for label in "$@"; do
    case "$label" in
        dev*) r1/run.sh "recheck_$label" default oracle ;;
        fresh*|blind*) r1/run.sh "recheck_$label" "$(cat r1/locked/unseen.seed)" oracle ;;
        *) r1/run.sh "recheck_$label" default "$label" ;;
    esac
done
