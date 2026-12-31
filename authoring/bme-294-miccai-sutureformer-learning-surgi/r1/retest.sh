#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
cd "$a"
for name in "$@"; do
    case $name in
        bench-val*) TESTS_DIR=$a/r1/validation-tests ./run oracle "$name" ;;
        bench-dev*) ./run oracle "$name" ;;
        *) ./run "$name" "bench-$name" ;;
    esac
done
