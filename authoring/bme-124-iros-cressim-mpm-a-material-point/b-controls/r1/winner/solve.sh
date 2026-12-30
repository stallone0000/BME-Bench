#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c hashes
cp identify.cpp /workspace/
cp core/* /workspace/core/
