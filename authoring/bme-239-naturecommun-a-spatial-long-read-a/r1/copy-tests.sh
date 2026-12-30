#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
src="$a/../../tasks/$id/tests"
mkdir -p "$1"
cp -r "$src" "$1/"
sed -i "s/seed = 4187110 +/seed = $2 +/" "$1/tests/grade.py"
diff "$src/grade.py" "$1/tests/grade.py" || test $? = 1
