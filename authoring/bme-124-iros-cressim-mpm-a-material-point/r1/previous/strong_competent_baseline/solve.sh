#!/bin/sh
set -eu
base=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
cd /workspace
cp "$base"/blind-core/*.h core/
cp "$base"/joint.cpp identify.cpp
