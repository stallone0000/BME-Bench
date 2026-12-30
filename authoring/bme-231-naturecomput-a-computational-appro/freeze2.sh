#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
d=$(dirname "$(dirname "$a")")/tasks/${a##*/}
cd "$d"
sha256sum instruction.md task.toml environment/* solution/* tests/* > "$a/freeze2.sha256"
