#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t="$a/../../tasks/${a##*/}"
mkdir -p "$a/local"
cp "$t/environment/src/"* "$a/local/"
cd "$a/local"
sed "s|/workspace/src|$a/local|;s|/solution/|$t/solution/|" "$t/solution/solve.sh" | bash
if [ -n "${1:-}" ]; then
 sed -i '/^#include "kernel.hpp"/,$d' alignment_utils.cpp
 cat "$a/a-controls/$1.inc" >> alignment_utils.cpp
fi
g++ -O3 -DNDEBUG -std=c++17 *.cpp -o "$a/${1:-oracle}"
