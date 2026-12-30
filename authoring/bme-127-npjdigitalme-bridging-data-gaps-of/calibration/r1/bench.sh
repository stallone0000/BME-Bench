#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")/../..
a=$(realpath "$a")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
        -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:r1" \
        bash -ec 'bash /solution/solve.sh; cd /tmp; sed "s/for i,c in enumerate(cases):/for i,c in enumerate(cases[:1]):/;s:Path(__file__).resolve().with_name(\x27bank.py\x27):Path(\x27/tests/bank.py\x27):;s/    except BaseException as exc:/    except BaseException as exc:\n        raise/" /tests/grade.py > bench.py; python3 -I -m cProfile -s tottime bench.py > prof; head -42 prof; head -29 results.json'
