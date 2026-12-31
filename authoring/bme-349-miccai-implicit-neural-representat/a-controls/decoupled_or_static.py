import numpy as np
from scipy.ndimage import map_coordinates
from scipy.linalg import solve
from field import Motion, MODES, K

def system(H, g):
    return solve(H,g,assume_a='pos',check_finite=False)

def basis(x, radii):
    m,w,b = np.array(MODES).T
    r = np.linalg.norm(x,axis=1)[:,None]
    h = np.ptp(radii)/2
    angle = np.arctan2(x[:,1],x[:,0])[:,None]
    phase = m*angle + w*(r-radii.mean())/h + b
    A = np.sin(phase)
    C = np.cos(phase)
    dx = C*(np.cos(angle)*w/h-np.sin(angle)*m/r)
    dy = C*(np.sin(angle)*w/h+np.cos(angle)*m/r)
    # Curvature penalty on the chart with separate angular and depth scales.
    R = np.vstack([A*(w/h)**2, C*w*m/(r*h), A*(m/r)**2])
    L = R.T@R + .0001*np.eye(K)
    return A,dx,dy,L

def fit_tracks(points, anchors, radii,L):
    ok = np.isfinite(anchors[:,0])
    B = basis(points[ok], radii)[0]
    y = (anchors-points)[ok]
    weights = np.ones(len(y))
    for lam in [60,25,12,8,6]:
        M = B.T*weights
        z = system(M@B + lam*L,M@y)
        weights = 1/(1+np.sum((B@z-y)**2,axis=1)/4)
    return z

def interp(img, xy):
    rc = (xy[:,::-1]+47.5).T
    return np.stack([map_coordinates(c,rc,order=1) for c in img.transpose(2,0,1)],1)

def dense_grid(radii):
    a = np.arange(72)*np.pi/36
    return (np.stack([np.cos(a),np.sin(a)],1)[:,None,:] *
            np.linspace(*radii,10)[None,:,None]).reshape(-1,2)

class Tracker(Motion):
    def _encode(self, source_images, target_images, case):
        radii = case['radii']
        x = dense_grid(radii)
        A,X,Y,L = basis(x,radii)
        k = 2*np.pi/case['pitch']
        axis = np.arange(96)-47.5
        demod = np.exp(-1j*k*np.stack(np.meshgrid(axis,axis),-1))
        ref = interp(source_images[0]*demod,x)
        codes = []
        for frame in case['anchors']:
            z = fit_tracks(case['points'],frame,radii,L)
            codes.append(z.T.ravel())
        return np.array(codes)
