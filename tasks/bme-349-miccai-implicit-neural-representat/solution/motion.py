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
    L = R.T@R + .000001*np.eye(K)
    L += (A.T@A)*(.002*(m/5)**10)
    return A,dx,dy,L

def fit_tracks(points, anchors, radii,L):
    ok = np.isfinite(anchors[:,0])
    B = basis(points[ok], radii)[0]
    y = (anchors-points)[ok]
    weights = np.ones(len(y))
    for lam in [145,90,60,40,28]:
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
        for i,frame in enumerate(target_images):
            z = fit_tracks(case['points'],case['anchors'][i],radii,L)
            img = frame*demod
            for it,lam in enumerate([45,18,6,2,1,.8,.8,.8,.8]):
                u = A@z
                obs = interp(img,x+u)
                residual = -np.angle(obs*ref.conj()*np.exp(1j*k*u))/k
                amp = abs(obs)*abs(ref)
                wt = np.minimum(1,amp/(np.median(amp,axis=0)+1.e-6))
                threshold = max(.29,2.5*.67**it)
                wt /= (1+(residual/threshold)**2)
                w = np.sqrt(wt.prod(1))
                grad = np.stack([X@z,Y@z],axis=2)+np.eye(2)
                target = u + np.einsum('nij,nj->ni',grad,residual)
                M = A.T*w
                H = M@A + lam*L
                g = M@target
                if it < 2:
                    z = system(H,g)
                    continue
                # Linearize det(F); preserve coherent changes in slice area.
                f,gxy,gyx,h = grad.reshape(-1,4).T
                jac = f*h-gxy*gyx
                B = np.hstack([X*h[:,None]-Y*gyx[:,None],
                               Y*f[:,None]-X*gxy[:,None]])
                B -= B.mean(axis=0)
                rhs = B@z.T.ravel()-(jac-jac.mean())
                lhs = 110.*(B.T@B)
                lhs[:K,:K] += H
                lhs[K:,K:] += H
                z = system(lhs,g.T.ravel()+110.*(B.T@rhs)).reshape(2,K).T
            codes.append(z.T.ravel())
        raw = np.array(codes)
        # Share motion patterns inferred from the sequence.
        traces = (raw.reshape(-1,K)@A.T).reshape(len(raw),-1)
        U,s,_ = np.linalg.svd(traces,full_matrices=False)
        filt = U@np.diag(s**2/(s**2+2.7**2))@U.T
        # High-order modes have less sensitivity to bulk motion.
        smooth = U@np.diag([1.,.94,.42,.14,.10,.10])@U.T
        out = filt@raw
        mask = np.tile(np.array(MODES)[:,0]>1,2)
        out[:,mask] = (smooth@raw)[:,mask]
        return out
