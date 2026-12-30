#!/bin/bash
set -eu
exec "$(dirname "$(realpath "$0")")/r1/run.sh" "$@"
