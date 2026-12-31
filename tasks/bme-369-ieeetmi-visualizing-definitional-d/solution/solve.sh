#!/bin/bash
set -eu
cd /workspace
sed -i '/^function U = recover(path)/,$d' core/jointSpace.m
cat >> core/jointSpace.m <<'END'
function U = recover(path)
    U = bridge(path);
end
END
cp "$(dirname "$(realpath "$0")")/inverse.py" restore.py
