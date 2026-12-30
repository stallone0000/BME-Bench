#!/bin/bash
# Usage: variant.sh NAME 'python statements appended to scenarios.py' MODE...  (calibration only)
set -eu
cd "$(dirname "$0")"
name=$1; patch=$2; shift 2
id=bme-118-icra-a-synergistic-framework-for-l
rm -rf variants/$name && mkdir -p variants && cp -r ../../../../tasks/$id/tests variants/$name
printf '\n%s\n' "$patch" >> variants/$name/scenarios.py
TESTS=$PWD/variants/$name SET=var-$name bash run.sh "$@"
