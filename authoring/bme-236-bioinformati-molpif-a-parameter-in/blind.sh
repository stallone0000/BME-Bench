#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )); then
    set -- fresh-expanded1 fresh-expanded2
fi
exec ./verify.sh "$@"
