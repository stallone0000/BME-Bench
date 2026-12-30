#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(realpath ..)
t=$(realpath ../../../tasks/${a##*/})
(cd "$t"; find . -type f -print0 | sort -z | xargs -0 sha256sum) >manifest.sha256
(cd "$t"; sha256sum -c "$a/r2/manifest.sha256")
