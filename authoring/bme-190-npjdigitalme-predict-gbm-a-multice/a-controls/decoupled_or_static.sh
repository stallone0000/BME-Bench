#!/bin/sh
set -eu
. /controls/planning.sh
p=preprocessing/norm_ss_coregistration.py
sed -i '/^    return field(affine)/,$d' "$p"
cat >> "$p" <<'PY'
    # Robust global correction from centres of the two foreground supports.
    x = grid[pre[0]>0].mean(0)
    y = grid[post[0]>0].mean(0)
    affine[:3,3] = y - affine[:3,:3]@x
    return field(affine), field(np.linalg.inv(affine))
PY
