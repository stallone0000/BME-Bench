#!/bin/bash
set -eu
sed -i '/^# === EDIT BELOW ===/q' /workspace/evaluation_hook.py
cat >>/workspace/evaluation_hook.py <<'PY'
from scipy.optimize import linear_sum_assignment


def overlap(a,b):
    inter = np.maximum(np.minimum(a[...,2:4],b[...,2:4])-np.maximum(a[...,:2],b[...,:2]),0).prod(-1)
    return inter/((a[...,2:4]-a[...,:2]).prod(-1)+(b[...,2:4]-b[...,:2]).prod(-1)-inter)


def associate(old,rows,affinity,spacing):
    n = len(old)
    out = np.full(len(rows),-2)
    keep = []
    for j in n+np.argsort(-rows[n:,4]):
        if min(rows[j,:2]) < 0 or rows[j,2]>144 or rows[j,3]>120:
            continue
        if rows[j,4]>.32 and not any(overlap(rows[j],rows[k])>.38 for k in keep):
            keep.append(j)
            out[j] = -1
    if n and keep:
        iou = overlap(np.array([p[-1,1:5] for p in old])[:,None],rows[keep])
        for i,k in zip(*linear_sum_assignment(-iou)):
            if iou[i,k]>.15:
                out[keep[k]] = i
    return out


def finish(history,spacing,series):
    if 2<=len(history)<=10:
        return history[:,1:5]
PY
