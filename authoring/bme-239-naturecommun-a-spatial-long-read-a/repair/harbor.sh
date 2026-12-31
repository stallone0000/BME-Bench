#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
harbor run -p "../../../tasks/$id" -a "$1" -o "$PWD/harbor" --job-name "sql-239-$2-$1" > "harbor-$2-$1.log" 2>&1
