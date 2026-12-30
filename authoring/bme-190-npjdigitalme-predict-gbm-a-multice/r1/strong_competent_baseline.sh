#!/bin/bash
# Joint packet registration with an opposing low-order shim field.
set -eu
. /controls/planning.sh
g++ -std=c++17 -O3 -ffast-math -fPIC -shared /solution/interp.cpp -o preprocessing/interp.so
p=preprocessing/norm_ss_coregistration.py
sed -i '/^    return field(affine)/,$d' "$p"
echo '    return refine(pre, post, spacing, field(np.linalg.inv(affine)), baseline, follow)' >> "$p"
cat /controls/shim.py >> "$p"
