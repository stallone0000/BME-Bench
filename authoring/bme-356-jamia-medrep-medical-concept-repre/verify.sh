#!/bin/bash
set -eu
cd "$(dirname "$0")"
for i in 1 2; do
    bash dev.sh oracle bash /tests/test.sh > logs/dev$i 2>&1
    tail -7 logs/dev$i
    grep -qx '1.0' logs/dev$i
done
for i in 1 2; do
    bash dev.sh oracle bash /controls/independent.sh > logs/unseen$i 2>&1
    tail -7 logs/unseen$i
    grep -qx '1.0' logs/unseen$i
done
