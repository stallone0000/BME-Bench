#!/bin/bash
# Optional proof of the packaged upstream execution path.
set -eu
cd /workspace
/solution/solve.sh
g++ -O0 --coverage -std=c++17 src/*.cpp -o mapper
python3 -B - <<'PY' >/tmp/families
import sys
sys.path.insert(0,'/tests')
from suite import batch
sys.stdout.buffer.write(batch(10921,6,1)[0])
PY
./mapper </tmp/families >/dev/null
gcov -f mapper-*.gcno >/dev/null
for module in sketch sketch_cache sequence_utils alignment_utils; do
    echo "$module"
    grep -E 'cache.l;|cache.buf\[cache.buf_i\] =|sketches.push_back\(cache.min\)|clear_buffer\(MAX_W\)|std::transform\(fwd.rbegin|return \*max_it \+ std::log1p|return std::pow\(10.0' "$module.cpp.gcov" || true
done
