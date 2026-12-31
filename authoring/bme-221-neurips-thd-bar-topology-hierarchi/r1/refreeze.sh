#!/bin/bash
set -eu
dir=r1/$1
mkdir "$dir"
cp r1/{freeze.py,frozen.sha256,validation.seed,build.log} "$dir/"
cp "$t/environment/CONTRACT.md" "$t/tests/evaluate.py" "$dir/"
for item in r1/{oracle-dev,oracle-$(cat r1/validation.seed),r0_winner-dev,standalone_bypass-dev,nop-dev,strong_competent_baseline-dev,decoupled_or_static-dev}; do if [[ -d $item ]]; then mv "$item" "$dir/"; fi; done
if [[ "$1" = third-freeze ]]; then
    cp r1/previous.py "$dir/freeze.py"
    sed -i "s/^RECORDINGS = 12/RECORDINGS = (12, 12, 12, 24)/; s/in range(RECORDINGS):/in range(RECORDINGS[r_idx]):/" "$t/tests/evaluate.py"
    sed -i "s/four regimes of twelve independent 24-packet recordings each/60 independent 24-packet recordings (12 each for drift, reseating and impulses, 24 for the more variable combined regime)/" "$t/environment/CONTRACT.md"
fi
if [[ "$1" = fourth-freeze ]]; then python3 r1/zone.py; fi
if [[ "$1" = sixth-freeze ]]; then
    sed -i "s/^RECORDINGS = (12, 12, 12, 24)/RECORDINGS = (24, 24, 24, 24)/" "$t/tests/evaluate.py"
    sed -i "s/60 independent 24-packet recordings (12 each for drift, reseating and impulses, 24 for the more variable combined regime)/96 independent 24-packet recordings (24 each for drift, reseating, impulses and combined disruption)/" "$t/environment/CONTRACT.md"
fi
python3 -B r1/freeze.py write >/dev/null
python3 -B handoff.py
docker build --network=none -t bmebench-a-$id:r1 "$t/environment" >r1/build.log 2>&1
find "$t" -type f | sort | xargs sha256sum > r1/frozen.sha256
python3 -c 'import secrets;print(10**7+secrets.randbelow(9*10**7))' | tee r1/validation.seed
./run.sh oracle "$(cat r1/validation.seed)"
