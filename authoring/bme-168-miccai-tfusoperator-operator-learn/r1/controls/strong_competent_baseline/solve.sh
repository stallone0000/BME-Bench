#!/bin/bash
set -eu
cd /workspace
src="$(dirname "$(readlink -f "$0")")"
cp "$src/inverse.py" inverse.py
for module in encoder model decoder; do
    sed -i '/^    # Extension point/,$d' models/$module.py
    echo '    # Extension point' >> models/$module.py
    cat "$src/$module.inc" >> models/$module.py
done
