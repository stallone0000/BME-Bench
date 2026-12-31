#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=$(basename "$PWD")
(cd ../..; sha256sum -c authoring/$id/r1/frozen.sha256)
sha256sum -c r1/controls.sha256
(cd a-controls/r0_winner && sha256sum -c SHA256SUMS)
python3 r1/recover.py >r1/logs/recovery
python3 r1/audit.py >r1/logs/audit
cat r1/logs/audit
for pair in dev:dev validation:validation holdout:holdout winner:r0_winner strong:strong_competent_baseline static:decoupled_or_static bypass:standalone_bypass nop:nop; do
   for ext in json log; do
     if [ -s "r1/logs/locked-${pair%:*}.$ext" ]; then mv "r1/logs/locked-${pair%:*}.$ext" "r1/logs/${pair#*:}.$ext"; fi
     test -s "r1/logs/${pair#*:}.$ext"
   done
done
python3 -B r1/report.py
cat A-STATUS.json
