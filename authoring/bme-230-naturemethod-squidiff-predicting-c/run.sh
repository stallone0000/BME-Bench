#!/bin/bash
set -eu
exec "$(dirname "$0")/r2/run.sh" "$@"
