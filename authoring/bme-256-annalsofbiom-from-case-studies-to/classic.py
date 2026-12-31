from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve


def deconvolve(f, rad, sigma, noise):
    # Boundary-aware finite-difference Tikhonov with axial curvature prior.
    n,_,nz,nt,_ = f.shape
    x,y = np.indices((n,n))-(n-1)/2
    dist = np.hypot(x,y)
    inside = dist < rad
    use = dist < rad+1.1
    F = gaussian_filter1d(np.eye(n),sigma[0],axis=0,mode='nearest')
    ii,jj = np.where(inside)
    I,J = np.where(use)
    A = F[I[:,None],ii]*F[J[:,None],jj]
    G = gaussian_filter1d(np.eye(nz),sigma[2],axis=0,mode='nearest')
    D = np.diff(np.eye(nz),n=2,axis=0)
    R = solve(G.T@G+4*D.T@D,G.T,assume_a='pos')
    # Fit each slice to all in-FOV samples under a wall-aware curvature penalty.
    N = len(ii)
    L = np.zeros((N,N))
    ids = np.full(inside.shape,-1)
    ids[inside] = np.arange(N)
    rows = np.arange(N)
    for i,j in [(1,0),(-1,0),(0,1),(0,-1)]:
        idx = ids[ii+i,jj+j]
        ok = idx>=0
        L[rows[ok],idx[ok]] = -1
        h = np.sqrt(rad**2-(x[inside]*j+y[inside]*i)**2)-(x[inside]*i+y[inside]*j)
        L[rows,rows] += 1/np.clip(h,.10,1)
    Y = f[use]
    out = np.zeros_like(f)
    for d in range(3):
        # Mild singular-value shrinkage after robust inversion.
        y = Y[...,d]
        z = R@y
        M = z.reshape(len(I),-1)
        T = solve(A.T@A+[.076,.076,.035][d]*(L.T@L),A.T,assume_a='pos')
        X = T@M
        for _ in range(4):
            P = A@X
            X = T@(P+np.clip(M-P,-2*noise[d],2*noise[d]))
        a,b,c = np.linalg.svd(X.reshape(-1,nt),full_matrices=False)
        floor = np.median(b[10:])
        V = (a*np.maximum(b-2*floor**2/np.maximum(b,1e-10),0))@c
        out[...,d][inside] = V.reshape(N,nz,nt)
    return out


def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    rad = radius/spacing[0]
    f,noise,_,_ = fuse(vel,mag,venc,rad)
    return project(deconvolve(f,rad,sigma,noise),spacing,radius)
