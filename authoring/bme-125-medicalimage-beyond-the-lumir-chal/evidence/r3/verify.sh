#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(realpath ../..)")
(cd ../../../..; sha256sum -c "authoring/$id/evidence/r3/current.sha256")
for suite in dev fresh holdout blind unseen check; do bash run.sh verified ${suite}1 ${suite}2 & done
wait
