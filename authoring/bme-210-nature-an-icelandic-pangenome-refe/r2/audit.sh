#!/bin/bash
set -euo pipefail
base=$(dirname "$(realpath "$0")")
a=$(dirname "$base")
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
name=sql-a210-r2-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory 4g -v "$base:/audit:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:r2" bash -ec '
    /solution/solve.sh
    g++ -Isrc -std=c++17 -O2 /audit/audit.cpp src/{alignment,sequence}_utils.cpp -o /tmp/check
    /tmp/check
    g++ -O0 --coverage -std=c++17 src/*.cpp -o mapper
    g++ -O2 -std=c++17 /tests/verifier_core.cpp -o /tmp/generate
    /tmp/generate gen-regime 3 2 /tmp/families /tmp/truth
    ./mapper </tmp/families >/tmp/out
    /tmp/generate score /tmp/truth /tmp/out
    gcov -f mapper-*.gcno >/dev/null
    for module in sketch sketch_cache sequence_utils alignment_utils; do
        echo "$module"
        grep -E "cache.l;|cache.buf\[cache.buf_i\] =|sketches.push_back\(cache.min\)|clear_buffer\(MAX_W\)|std::transform\(fwd.rbegin|return \*max_it \+ std::log1p|return std::pow\(10.0" "$module.cpp.gcov" || true
    done
    ' | tee "$base/audit.log"
