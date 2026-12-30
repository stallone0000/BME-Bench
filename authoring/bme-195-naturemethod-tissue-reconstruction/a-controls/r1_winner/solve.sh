#!/bin/bash
set -eu
cd /solution
sha256sum -c SHA256SUMS
cp models/*.py /workspace/models/
