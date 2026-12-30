#!/bin/bash
set -eu
cd "$(dirname "$0")"
(
for k in nop standalone-bypass naive strong-competent-baseline greedy; do ./release.sh "$k" "$k"; done
) &
one=$!
(
for k in joint adaptive tv; do ./release.sh "$k" "$k"; done
) &
two=$!
(
for k in budgeted conservative; do ./release.sh "$k" "$k"; done
) &
three=$!
wait $one
wait $two
wait $three
