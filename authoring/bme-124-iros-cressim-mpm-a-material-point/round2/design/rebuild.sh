#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh bash -ec 'seq 0 24 360 | xargs -P 4 -n 1 bash /study/batch.sh'
bash freeze.sh 384
