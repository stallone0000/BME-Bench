#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
t=$(realpath ../../../tasks/"$(basename "$(dirname "$PWD")")")
cd "$t"
if grep -riEn 'Naghavi|ehsanngh|Kassab|DeepCardio|npj|digital.?medicine|mirror|arxiv|10\.1038|zhousongtang|spark-7873|/home/|/data/shared|https?://|github|2506\.08987|Boddeti|a0b271a9' .; then exit 1; fi
test -z "$(find . -type l -print)"
test "$(find . -type f|wc -l)" -eq 16
sha256sum environment/* instruction.md task.toml
