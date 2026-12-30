#!/bin/bash
set -eu
cd "$(dirname "$0")"
base=../../../easy-pool/$(basename "$(realpath ..)")__round-0/solution/solve.sh
{ head -10 "$base"; cat "${1:-body}"; tail -2 "$base"; } > "${2:-../../../tasks/$(basename "$(realpath ..)")/solution/solve.sh}"
