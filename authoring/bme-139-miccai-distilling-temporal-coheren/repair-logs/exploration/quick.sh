a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --cpus 2 --memory 3g -v $t/tests:/tests:ro -v $t/solution:/solution:ro -v $a/quick.py:/probe.py:ro bmebench-a-$id:dev bash -ec '/solution/solve.sh; PYTHONPATH=/workspace:/tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u /probe.py'
