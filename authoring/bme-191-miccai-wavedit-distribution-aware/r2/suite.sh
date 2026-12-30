#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for spec in 'oracle fresh 1' 'oracle dev 1' 'r1_winner dev 1' 'adapted_winner dev 1' 'strong_competent_baseline dev 1' 'decoupled_or_static dev 1' 'standalone_bypass dev 1' 'nop dev 1' 'oracle fresh 2' 'oracle dev 2'; do
    echo "$spec"
    ./control.sh $spec
done
