#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
T="$(realpath ../../tasks/$id)"
python3 r2beam.py plain256c18 256
for width in 256 512; do
 python3 r2beam.py tuned${width}a $width .55 1 2 340 1.8 36 20 .05 .15 8000 8000
 python3 r2beam.py tuned${width}b $width .46 1 1.35 119 .3 43 6 .05 .15 16000 10000
 python3 r2beam.py tuned${width}c $width .55 1 2 340 1.8 42 8 .05 .15 25000 15000
done
python3 r2beam.py strong_competent_baseline 512 .55 1 2 340 1.8 36 20 .05 .15 50000 26000
rm -f a-controls/strong_competent_baseline/kernel.cpp
mkdir -p a-controls/r2_bypass
cp "$T/solution/kernel.cpp" a-controls/r2_bypass/
sed '/^sed -i .*def compress/,$d' a-controls/standalone_bypass/solve.sh > a-controls/r2_bypass/solve.sh
sed -n '/^sed -i .*def compress/,$p' "$T/solution/solve.sh" >> a-controls/r2_bypass/solve.sh
chmod +x a-controls/r2_bypass/solve.sh
(cd "$T" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >r2/frozen.sha256
docker build -t bmebench-a-$id:dev "$T/environment" >r2/build.log 2>&1
