#!/bin/bash
set -eu
cd "$(dirname "$0")"
A=$PWD
T=$(realpath "../../tasks/${PWD##*/}")
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
cd "$d"
cp "$T/environment/"{*.c,*.h,*.cpp,*.hpp} .
for f in seed pe; do sed -i '/^\/\/ EXTENSION POINT$/q' "$f.cpp"; done
cat "$T/solution/extend.inc" >> seed.cpp
cat "$T/solution/pair.inc" >> pe.cpp
gcc -O2 -c bwt.c kalloc.c
g++ -O2 -std=c++17 -I. -I"$T/tests" -DAUDIT driver.cpp seed.cpp pe.cpp "$A/validate.cpp" *.o -o check
./check
