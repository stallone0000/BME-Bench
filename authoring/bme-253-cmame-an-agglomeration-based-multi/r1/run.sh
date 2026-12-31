#!/bin/bash
set -eu
exec "$(dirname "$0")/r1/final.sh" "$@"
