#!/bin/bash
set -eu
cd /workspace
cat > oct_point_cloud.py <<'PY'
import numpy as np
from geometry import SegmentedCloud


class OctPointCloud(SegmentedCloud):
    def find_needle_tip(self, frame, state):
        # Robust fixed-slope line fit and support test, followed by encoder fusion
        r,d,c = self.needle_points.T
        offset = d*6-8*c-12*abs(r-2)
        inside = abs(r-2)<=1
        b = np.median(offset[inside])
        inlier = inside & (abs(offset-b)<13)
        origin = state.setdefault('origins',[])
        travel = frame.travel/np.sqrt(2)
        for j in (1,2,3):
            cols = np.unique(c[inlier & (r==j)])
            if len(cols)<4:
                continue
            blocks = np.split(cols, np.where(np.diff(cols)>4)[0]+1)
            main = max(blocks,key=len)
            end = 8*main[-1]+10*abs(j-2)-travel
            if 270<=end<=452:
                origin.append(end)
        # Upper quantile to account for obscured distal segments. Refine with a
        # local robust centre so a few specular returns have limited leverage.
        if origin:
            a = np.asarray(origin)
            q = np.percentile(a,75)
            x0 = np.median(a[abs(a-q)<=9]) if np.any(abs(a-q)<=9) else q
        else:
            x0 = 395
        x = np.clip(x0,350,440)+travel
        state.setdefault('lines',[]).append(offset[inlier].mean())
        return x,x+np.mean(state['lines'])

    def inpaint_layers(self, tip, frame, state):
        # Robust moving least squares. Small footprint to retain high curvature.
        result = []
        for label in (2,3):
            depths = self.depth_map(label)*6
            row,col = np.nonzero(depths)
            x,y = (col*8-tip[0])/100,(row-2)*.25
            near = abs(x)<2.3
            x,y,b = x[near],y[near],depths[row[near],col[near]]
            A = np.column_stack([np.ones_like(x), x, y, x*x, x*y, y*y])
            prior = np.exp(-.5*(x*x+y*y))
            w = prior
            for k in range(6):
                G = A.T*w
                beta = np.linalg.solve(G@A + np.diag([0,.02,.03,.03,.15,.8]),G@b)
                err = b-A@beta
                scale = max(6.,1.48*np.median(abs(err)))
                w = prior/(1+(err/(1.8*scale))**2)
            result.append(beta[0])
        return result
PY
cat > ros_depth_control.py <<'PY'
import numpy as np


class ROSDepthControl:
    def __init__(self, target_depth, max_vel):
        self.target_depth = target_depth
        self.max_vel = max_vel
        self.rate = 0
        self.level = None

    def update_insertion_velocity(self, current_depth, tip, layers, frame, state):
        # Alpha-beta depth filter and two-sample forecast with drive lag and
        # a recoil allowance during braking. Avoid full-speed impact at the goal.
        u = .115/np.sqrt(2)
        target = tip[1]+(self.target_depth-current_depth)*(layers[1]-layers[0])
        if self.level is None:
            self.level = target
        delta = np.clip(target-self.level-self.rate,-30,30)
        self.level += self.rate+.81*delta
        self.rate = np.clip(.72*self.rate+.29*delta,-9,9)
        gap = self.level+2*self.rate-tip[1]-u*frame.pending
        if gap<=16:
            return 0
        return min(self.max_vel,.72*(gap-10)/u)
PY
