set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath ../../tasks/$id)
candidate=$task/solution
if [[ $1 == strong ]]; then candidate=$PWD/a-controls/r4/strong_competent_baseline; fi
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/development/r4:/d:ro" -v "$candidate:/candidate:ro" bmebench-a-$id:dev bash -ec '
if test -f /candidate/solve.sh; then bash /candidate/solve.sh; else cp /candidate/*.py .; fi
PYTHONPATH=/workspace python3 /d/probe.py' > results/r4/$2.txt
