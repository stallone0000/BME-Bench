#!/bin/bash
set -eu
cd "$(dirname "$0")"
for i in 1 2; do
    bash dev.sh oracle bash /controls/blind.sh > logs/blind$i 2>&1
    tail -7 logs/blind$i
    grep -qx '1.0' logs/blind$i
done
