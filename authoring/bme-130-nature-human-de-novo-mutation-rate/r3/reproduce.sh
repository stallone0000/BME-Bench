#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$(dirname "$PWD")")
t=$(realpath "../../../tasks/$id")
image="bmebench-a-$id:dev"
(cd "$t"; sha256sum -c "$OLDPWD/freeze.sha256")
(cd ..; sha256sum -c r2/controls.sha256 r3/b_strong.sha256)
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g "$image" bash -ec 'uname -m; id; ls -la; sha256sum *' >image.log
python3 audit.py
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$t/solution:/solution:ro" -v "$t/tests:/src:ro" -v "$PWD:/audit:ro" -e PYTHONPATH=/workspace:/src "$image" bash -ec 'bash /solution/solve.sh; python3 /audit/dense.py; python3 /audit/check.py' > check.log
seed=$(cat fresh.seed)
for i in 1 2; do bash run.sh oracle dev$i; done
for i in 1 2; do bash run.sh oracle unseen$i "$seed"; done
for k in nop standalone_bypass decoupled_or_static b_strong; do bash run.sh "$k" proof_"$k"; done
for k in strong winner; do
  src=strong_competent_baseline
  if [[ $k == winner ]]; then src=r1_winner; fi
  bash run.sh "$src" proof_"$k"
  bash run.sh "$src" proof_"$k"Fresh "$seed"
done
python3 report.py
