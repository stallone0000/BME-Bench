#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec ./r1run.sh "${1:-oracle}" "${2:-manual-${1:-oracle}}" "${3:-}"
