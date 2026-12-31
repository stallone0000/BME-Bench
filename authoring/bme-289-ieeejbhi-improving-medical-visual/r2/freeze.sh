#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-289-ieeejbhi-improving-medical-visual
t=$(realpath "../../../tasks/$id")
python3 audit.py "$t" > audit.log
(cd "$t"; find . -type f | sort | xargs sha256sum) > frozen.sha256
sha256sum ../a-controls/{r1_winner,strong_competent_baseline,decoupled_or_static,nop,standalone_bypass}/* >controls.sha256
python3 integrity.py | tee integrity.log
docker build -t bmebench-a-$id:r2 "$t/environment" >build.log 2>&1
bash reader_check
if [[ ! -e validation.seed ]]; then python3 -c 'import secrets; print(100000000+secrets.randbelow(900000000))' > validation.seed; fi
