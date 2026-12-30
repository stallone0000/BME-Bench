#!/bin/bash
set -eu
cd "$(dirname "$0")"
for c in "$@"; do
    ./run.sh "$c" "/controls/$c.sh"
    test "$(cat "$c/reward.txt")" = 0.0
done
