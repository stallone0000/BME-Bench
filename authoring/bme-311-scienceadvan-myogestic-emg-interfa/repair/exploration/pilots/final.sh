#!/bin/bash
set -euo pipefail
mkdir -p repair/calibration
for n in dev-1 dev-2 fresh-1 fresh-2 nop standalone_bypass decoupled_or_static independent_baseline strong_competent_baseline endpoints; do
    until grep -q '^peak ' "repair/outputs/$n/console.log" 2>/dev/null; do sleep 2; done
done
mv repair/outputs/{dev-*,fresh-*,nop,standalone_bypass,decoupled_or_static,independent_baseline,strong_competent_baseline,endpoints} repair/calibration/
mv repair/{freeze.sha256,seed,holdout} repair/calibration/
python3 repair/calibrate.py
python3 check.py
docker build -q -t "bmebench-a-$id:dev" "$t/environment"
cp "$t/tests/run_verifier.py" repair/edge/
( cd "$t"; sha256sum solution/* tests/* environment/CONTRACT.md ) > repair/freeze.sha256
cmp <(head -3 repair/freeze.sha256) <(head -3 repair/calibration/freeze.sha256)
cp -r "$t/tests" repair/holdout
seed=$(python3 -c "import secrets;print(secrets.randbits(31))")
echo "$seed"|tee repair/seed
sed -i "s/master_seed: int = 20260311/master_seed: int = $seed/" repair/holdout/phantom_sim.py
(for i in 1 2; do repair/run.sh oracle "$a/repair/holdout" "fresh-$i"; done) &
(for i in 1 2; do repair/run.sh oracle "$t/tests" "dev-$i"; done) &
(for v in independent_baseline strong_competent_baseline; do repair/run.sh "$v" "$t/tests" "$v"; done) &
(for v in nop standalone_bypass decoupled_or_static; do repair/run.sh "$v" "$t/tests" "$v"; done; repair/run.sh oracle "$a/repair/edge" endpoints) &
wait
