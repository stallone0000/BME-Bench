#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
cd "$a/../.."
# Preserve original B records. Use the A image and a separate log directory.
sed -e 's/bmebench-b-\$id:verify/bmebench-a-$id:dev/' -e 's|"$b/$1|"$b/../recheck/replay-$1|g' "$a/b-controls/run.sh" | bash -s adaptive
