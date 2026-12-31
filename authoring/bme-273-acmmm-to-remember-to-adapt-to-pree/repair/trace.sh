#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for suite in "$@"; do
    ./run oracle "$suite" >repair/"$suite"1.json
    ./run oracle "$suite" >repair/"$suite"2.json
done
