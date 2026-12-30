#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
s=$(basename "$PWD")
t=../../tasks/$s
mkdir -p logs-r2/marker-study
for log in work1 work2 work3; do
    grep -q '^reward ' "logs-r2/$log.log"
done
for log in dev1 dev2 fresh1 fresh2 r1_winner decoupled_or_static strong_competent_baseline standalone_bypass nop; do
    grep -q '^reward ' "logs-r2/$log.log"
done
mv logs-r2/{dev1,dev2,fresh1,fresh2,r1_winner,decoupled_or_static,strong_competent_baseline,standalone_bypass,nop,early-winner,pilot1,pilot2,pilot3,build}.log logs-r2/{limits.json,calibration.txt,seeds.json,task.sha256} logs-r2/marker-study/
python3 calibrate-r2.py work1 work2 work3 | tee logs-r2/calibration.txt
python3 public-audit.py
docker build -t bmebench-a-$s:r2 "$t"/environment >logs-r2/build.log 2>&1
python3 - <<'PY'
import secrets,json
seeds={'dev1':734593,'dev2':601878,'fresh1':secrets.randbits(45),'fresh2':secrets.randbits(45)}
print(seeds)
open('logs-r2/seeds.json','w').write(json.dumps(seeds,indent=2)+'\n')
PY
