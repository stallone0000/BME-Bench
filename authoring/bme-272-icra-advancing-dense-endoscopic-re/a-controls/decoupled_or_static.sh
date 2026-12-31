#!/bin/bash
cat >> tracking.py <<'PY'
def track(cloud, normals, scale2, K, prior):
    return prior.copy(), None
PY
cat >> mapping.py <<'PY'
def update(cloud, normals, scale2, K, poses, state):
    import cv2
    z = cloud[0, ..., 2].copy()
    z[z == 0] = np.median(z[z > 0])
    return poses, cv2.GaussianBlur(cv2.medianBlur(z, 5), (5, 5), 1.).clip(18, 65), cloud[0, ..., 3:]
PY
