#!/bin/bash
# Optional proof of the packaged upstream execution path.
set -eu
cd /workspace
/solution/solve.sh
g++ -O0 --coverage -std=c++17 src/*.cpp -o mapper
g++ -O2 -std=c++17 /tests/gen_suite.cpp -o /tmp/generate
/tmp/generate /tmp 1 10921
cp /tmp/regime_4.in /tmp/families
head -2 /tmp/families
./mapper </tmp/families >/dev/null
gcov -f mapper-*.gcno >/dev/null
for module in sketch sketch_cache sequence_utils alignment_utils; do
    echo "$module"
    grep -E 'cache.l;|cache.buf\[cache.buf_i\] =|sketches.push_back\(cache.min\)|clear_buffer\(MAX_W\)|std::transform\(fwd.rbegin|return \*max_it \+ std::log1p|return std::pow\(10.0' "$module.cpp.gcov" || true
done
