#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-244-neurips-sctrilemma-balancing-ident
name=$1; shift
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-244-${name##*/}" -e PYTHONPATH=/workspace -v "$PWD:/private:ro" -v "$PWD/../../tasks/$id/solution:/oracle:ro" "bmebench-a-$id:dev" bash -ec '
case "$1" in
 oracle) bash /oracle/solve.sh ;;
 nop) : ;;
 standalone_bypass) cp /private/a-controls/standalone_bypass.py /workspace/ ;;
 *) sed -i "/raise NotImplementedError/,$ d" panel/vae.py; cat "/private/$1.py" >> panel/vae.py ;;
esac
shift
exec python3 /private/evaluate.py "$@"
' _ "$name" "$@"
