#!/bin/sh
set -eu
. /controls/planning.sh
p=preprocessing/norm_ss_coregistration.py
sed -i '/^    return field(affine)/,$d' "$p"
echo '    return optimize(pre, post, spacing, field(np.linalg.inv(affine)), follow)' >> "$p"
cat /controls/strong.py >> "$p"
