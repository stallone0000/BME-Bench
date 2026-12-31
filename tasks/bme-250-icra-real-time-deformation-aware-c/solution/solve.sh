#!/bin/bash
set -eu
cd /workspace
cat > oct_point_cloud.py <<'PY'
import numpy as np
from geometry import SegmentedCloud


class OctPointCloud(SegmentedCloud):
    def find_needle_tip(self, frame, state):
        row, depth, col = self.needle_points.T
        side = abs(row-2)
        offset = depth*6-col*8-side*12
        intercept = np.median(offset[side<=1])
        good = (side<=1)&(abs(offset-intercept)<14)
        offsets = state.setdefault('line', [])
        offsets.append(offset[good].mean())
        # Work in the initial encoder frame. Each bevel trace supplies a censored
        # measurement. Give limited influence to both breaks and stray highlights.
        travel = frame.travel / np.sqrt(2)
        hist = state.setdefault('ends', [])
        for j in (1,2,3):
            q = col[good & (row==j)]
            if q.size < 4:
                continue
            q = np.unique(q)
            breaks = np.flatnonzero(np.diff(q)>4)+1
            q = max(np.split(q,breaks), key=len)
            dense = q[3:][q[3:]-q[:-3] <= 5]
            if dense.size:
                hist.append(dense[-1]*8 + 10*abs(j-2) - travel)
        h = np.array(hist)
        if not h.size:
            x0 = col[good].max()*8-travel
        else:
            grid = np.arange(350,441,.5)
            e = h[:,None]-grid
            likelihood = np.where(abs(e)<=4, .06, np.where(e < -4, .006, .003))
            ll = np.log(likelihood).sum(axis=0)
            x0 = np.average(grid,weights=np.exp(ll-ll.max()))
        x = x0+travel
        return x, x+np.mean(offsets)

    def inpaint_layers(self, tip, frame, state):
        x,z = tip
        du = (np.arange(160)*8-x)[None,:] + np.zeros((5,1))
        dv = np.broadcast_to(np.arange(-2,3)[:,None]*25.,du.shape)
        local = abs(du)<315
        X,Y = du[local]/150, dv[local]/150
        s = X*X+Y*Y
        A = np.stack([np.ones_like(X), X, Y, np.expm1(-.5*s), np.expm1(-1.25*s)],axis=1)
        out = []
        for label in (2,3):
            b = self.depth_map(label)[local]*6
            base = (b>0)/(1+.6*s)
            w = base
            for it in range(5):
                at = A.T*w
                mat = at@A
                mat.flat[::6] += [0,.01,.12,.05,.07]
                beta = np.linalg.solve(mat,at@b)
                residual = b - A@beta
                w = base/(1+(residual/(30 if it==0 else 17))**4)
            out.append(beta[0])
        # Track global axial motion with strips far from the indentation.
        far = np.hstack([self.depth_map(2)[:, -24:], self.depth_map(3)[:, -24:]])*6
        initial = state.setdefault('far',far)
        ok = (far>0)&(initial>0)
        raw = (far-initial)[ok]
        motion = np.mean(raw[abs(raw-np.median(raw))<30])
        state.setdefault('motion',[]).append(motion)
        if frame.tick==0:
            state['reference'] = [self.depth_map(j)*6 for j in (2,3)]
        t = np.arange(160)*8
        # Resting anatomy ahead of the tip from the pre-contact scan.
        state['unloaded'] = []
        for data in state['reference']:
            valid = (data>0) & (abs(t-x)<95)
            state['unloaded'].append(np.median(data[valid])+motion)
        return out
PY
cat > ros_depth_control.py <<'PY'
import numpy as np


def periodic_covariance(delta):
    # Approximate slow motion plus a weak shorter-period component.
    return (170*np.cos(.21*delta)*np.exp(-.0015*delta**2)
            + 9*np.cos(.5*delta)*np.exp(-.003*delta**2) + 200)


class ROSDepthControl:
    def __init__(self, target_depth, max_vel):
        self.target_depth = target_depth
        self.max_vel = max_vel
        self.last = None

    def update_insertion_velocity(self, current_depth, tip, layers, frame, state):
        scale = .115/np.sqrt(2)
        pending = frame.pending*scale
        target = (self.target_depth-current_depth)*(layers[1]-layers[0])+tip[1]
        # Estimate local drift and attenuate isolated depth transients.
        if self.last is None:
            self.last = target
        innovation = target-self.last
        self.last = target - .24*np.clip(innovation,-15,15)
        history = state['motion']
        drift = 0.
        if len(history)>=5:
            t = np.arange(1-len(history),1)
            kernel = periodic_covariance(t[:,None]-t)
            coeff = np.linalg.solve(kernel+7*np.eye(len(history)),history)
            drift = (periodic_covariance(t-4)-periodic_covariance(t))@coeff
        p = self.target_depth
        base = np.dot([1-p,p],state['unloaded'])
        d = self.last-base
        # Recoil over the pending step and the hold. Partial relaxation toward
        # residual tenting. Shallow targets are closer to the puncture transient.
        retreat = np.clip(.62*(d-18)+5, 6, 40)
        remaining = self.last + .90*drift - tip[1] - pending - retreat
        if remaining < 5:
            return 0.
        return min(self.max_vel,.64*remaining/scale)
PY
