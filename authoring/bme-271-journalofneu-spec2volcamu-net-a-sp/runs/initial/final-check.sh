#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$PWD")
t="$(dirname "$(dirname "$PWD")")/tasks/$id"
tag="bmebench-a-$id:dev"
while docker ps -q --filter ancestor="$tag" | grep -q .; do sleep 3; done
for f in runs/{dev1,dev2,fresh1,fresh2,strong_competent_baseline}; do tail -1 "$f" | grep -Eq '^[01]\.0$'; done
mkdir runs/refined-pilot
mv runs/{dev1*,dev2*,fresh1*,fresh2*,nop,standalone_bypass,decoupled_or_static,strong_competent_baseline} runs/refined-pilot/
sed -i 's/\.0272,\.150,/.0283,.155,/' "$t/tests/verify.py"
sed -i 's/0.0272 |/0.0283 |/; s/0.150 |/0.155 |/' "$t/environment/CONTRACT.md"
cp "$t"/tests/* fresh/
seed=$(python3 -c 'import secrets;print(secrets.randbits(32))')
echo $seed > fresh.seed
sed -i "s/run(50819)/run($seed)/" fresh/verify.py
echo "$seed"
docker build -t "$tag" "$t/environment" > runs/build.log 2>&1
python3 audit.py > runs/audit
for suite in fresh dev; do
  (for i in 1 2; do { time ./run.sh reference "$suite" > "runs/$suite$i" 2>&1; } 2>"runs/$suite$i.time"; tail -6 "runs/$suite$i"; done) &
done
(for c in nop standalone_bypass decoupled_or_static strong_competent_baseline; do ./run.sh "$c" > "runs/$c" 2>&1; echo "$c"; tail -1 "runs/$c"; done) &
wait
