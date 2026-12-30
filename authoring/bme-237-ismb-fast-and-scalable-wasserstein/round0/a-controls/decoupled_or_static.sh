#!/bin/bash
set -eu
cat >panel/ot.py <<'PY'
import numpy as np
from .geometry import Geometry

class Transport(Geometry):
    def fit_distance_function(self, data):
        from scipy.optimize import isotonic_regression
        edge = data['edge'][:,0]
        centers = np.column_stack((edge,2*edge[:,-1]-edge[:,-2])) - .5*np.diff(edge)[:,:1]
        counts = data['counts'][:,:,0]
        obs = (counts@centers[...,None])[...,0]/counts.sum(2)
        avg = obs-self.score.mean(1,keepdims=True)
        grid = np.log(data['dose'])
        steps = [np.interp(grid,data['mix']@grid[::2],isotonic_regression(row).x.clip(0,6)) for row in avg]
        return np.repeat(np.array(steps)[...,None], self.score.shape[1],axis=2)
PY
