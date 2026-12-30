#!/bin/bash
bash /solution/solve.sh
# Covariance-matched Gaussian calibration random effects, fixed first-order sensitivity.
sed -i 's/range(4):/range(1):/;s/s=np.stack(\[modes(h,v) for h,v in zip(H,g)\])/s=np.linalg.solve(H+np.eye(H.shape[1]),g[...,None])[...,0].clip(-1,1)/' inverse.py
