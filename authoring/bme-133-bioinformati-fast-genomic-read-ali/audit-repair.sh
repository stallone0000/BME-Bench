#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
t=$(realpath "../../tasks/${PWD##*/}")
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$PWD/b-controls/check.cpp:/tmp/check.cpp:ro" -v "$t/tests:/tests:ro" \
    bmebench-a-bme-133-bioinformati-fast-genomic-read-ali:dev bash -euc '
    sed "/^int main/,\$d" /tests/audit.cpp >/tmp/model.inc
    g++ -I. -std=c++17 -O2 /tmp/check.cpp -o /tmp/check
    /tmp/check
    ./smoke.sh
    ' | tee evidence/audit.log
