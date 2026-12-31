import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import softmax

eye = np.eye(48)
lap = 2*eye-np.roll(eye,1,0)-np.roll(eye,-1,0)
bending = lap@lap
r = np.arange(48)
# Coupled active contours with edge posteriors, motion prediction, robust
# data weights, a local thickness target, and periodic bending stiffness.
def decode(t,phase,features,hint,history):
    base = history[0][2].astype(float)
    prior = history[min(len(history)-1,1)][2].astype(float)
    if len(history)>2:
        i,p,x,c = history[2]
        if i==t-2:
            prior += .65*(prior-x)
        elif abs(phase-p)<.10 or abs(phase-p)>.90:
            prior = .55*prior+.45*x
    guide = .72*prior + .28*gaussian_filter1d(hint,1.6,mode='wrap')
    radius = guide.copy()
    for blur,scale in [(1.55,2.5),(1.1,1.5),(.86,1.)]:
        grad = gaussian_filter(features[0],(.85,blur),order=(0,1),mode=('wrap','nearest'))
        response = np.stack([-grad/.020,grad/.016])
        p = softmax(response-.5*((r-radius[...,None])/scale)**2,axis=2)
        target = p@r
        conf = np.clip((p*response).sum(-1)/5,.03,1)
        conf /= 1+.35*((target-radius)**2+p@(r**2)-target**2)
        # Reference area converted to preferred thickness at current radius.
        mass = base[1]**2-base[0]**2
        thickness = np.sqrt(radius[0]**2+mass)-radius[0]
        w = .21
        blocks = [4*bending+.16*lap+np.diag(row+.025+w) for row in conf]
        system = np.block([[blocks[0],-w*eye],[-w*eye,blocks[1]]])
        rhs = conf*(target-base)+.025*(guide-base)
        diff = thickness-(base[1]-base[0])
        rhs += w*np.stack([-diff,diff])
        radius = base+np.linalg.solve(system,rhs.ravel()).reshape(2,48)
    radius[0] = np.clip(radius[0],4,40)
    radius[1] = np.clip(radius[1],radius[0]+2.05,43)
    return radius, float(6*conf.mean()-1)
