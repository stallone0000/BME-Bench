#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh bash -ec 'seq 0 24 456 | xargs -P 8 -n 1 bash /study/batch.sh'
bash freeze.sh 480
