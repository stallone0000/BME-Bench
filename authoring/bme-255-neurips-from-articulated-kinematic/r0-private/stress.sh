#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
d=$(mktemp -d "$PWD/stress.XXXXX")
trap 'rm -f "$d"/{verify.py,phantom.py,test.sh}; rmdir "$d"' EXIT
cp "../../tasks/$id/tests/"{test.sh,verify.py,phantom.py} "$d"
sed -i "s/^SEED = .*/SEED = $(cat stress-seed)/" "$d/verify.py"
./run.sh oracle "$d"
