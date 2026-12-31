#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
sed -i '/^func Identify(/,$d' sim/ni.go
cat "$here/identify.inc" >> sim/ni.go
cp "$here/inverse.go" sim/
gofmt -w sim/ni.go sim/inverse.go
