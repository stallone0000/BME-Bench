#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash pool.sh qualify.py "$1" "$2" >"$3"
