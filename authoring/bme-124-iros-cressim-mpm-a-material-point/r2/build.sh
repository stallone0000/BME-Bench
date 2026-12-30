#!/bin/bash
source "$(dirname "$0")/env.sh"
(cd "$t/environment"; sha256sum $(awk '{print $2}' ../tests/fixed.sha256) > ../tests/new; mv ../tests/new ../tests/fixed.sha256)
docker build --network none -t "$img" "$t/environment"
