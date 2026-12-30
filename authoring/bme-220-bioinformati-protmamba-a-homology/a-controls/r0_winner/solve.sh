#!/bin/bash
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
cp core/* /workspace/core/
