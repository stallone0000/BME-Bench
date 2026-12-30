#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash r3run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline b_joint
