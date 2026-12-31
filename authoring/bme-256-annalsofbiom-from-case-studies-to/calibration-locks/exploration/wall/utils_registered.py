import numpy as np
from background import gaussian_smooth_velocity
def unalias_velocity_laplacian_4d(
    vel_mps: np.ndarray,          # (X,Y,Z,T,3)
    venc_mps,                     # array-like (3,) in m/s or in mms/s there MUST be consisten with the vel_mps data
    spacing_xyz=(1.0, 1.0, 1.0),  # (dx,dy,dz)
    dt=1.0,                       # seconds (or frame spacing)
    temporal_scale=1.0,
):
    """
    De-alias 4D flow velocities by converting to wrapped phase, applying 4D Laplacian unwrapping,
    and converting back to velocity.

    Returns:
    vel_unaliased_mps : np.ndarray same shape as input
    n_wraps           : np.ndarray (X,Y,Z,T,3) integer wrap counts


    """
    vel = np.asarray(vel_mps)
    if vel.ndim != 5 or vel.shape[-1] != 3:
        raise ValueError(f"Expected vel shape (X,Y,Z,T,3), got {vel.shape}")

    venc = np.asarray(venc_mps, dtype=np.float64).reshape(3,)

    X, Y, Z, T, C = vel.shape
    dx, dy, dz = map(float, spacing_xyz)
    dt = float(dt)
    temporal_scale = float(temporal_scale)

    # --- helper: wrap to (-pi, pi] --- this function is called only if the input data are unwrapped velocities
    def wrap_pi(phi):
        return (phi + np.pi) % (2.0 * np.pi) - np.pi

    # --- build discrete Laplacian eigenvalues
    wx = 2.0 * np.pi * np.fft.fftfreq(X)  # rad/sample
    wy = 2.0 * np.pi * np.fft.fftfreq(Y)
    wz = 2.0 * np.pi * np.fft.fftfreq(Z)
    wt = 2.0 * np.pi * np.fft.fftfreq(T)

    lam_x = (-4.0 * (np.sin(wx / 2.0) ** 2)) / (dx * dx)
    lam_y = (-4.0 * (np.sin(wy / 2.0) ** 2)) / (dy * dy)
    lam_z = (-4.0 * (np.sin(wz / 2.0) ** 2)) / (dz * dz)
    lam_t = temporal_scale * (-4.0 * (np.sin(wt / 2.0) ** 2)) / (dt * dt)

    lam = (lam_x[:, None, None, None] +
           lam_y[None, :, None, None] +
           lam_z[None, None, :, None] +
           lam_t[None, None, None, :])  # (X,Y,Z,T), <=0, DC=0

    def lap(f):
        F = np.fft.fftn(f, axes=(0, 1, 2, 3))
        return np.fft.ifftn(lam * F, axes=(0, 1, 2, 3)).real

    def inv_lap(g):
        G = np.fft.fftn(g, axes=(0, 1, 2, 3))
        outF = np.zeros_like(G)
        mask = lam != 0.0
        outF[mask] = G[mask] / lam[mask]   # solve Poisson
        return np.fft.ifftn(outF, axes=(0, 1, 2, 3)).real

    two_pi = 2.0 * np.pi

    vel_unaliased = np.empty_like(vel, dtype=np.float32)
    n_wraps = np.empty_like(vel, dtype=np.int32)

    for d in range(3):
        # 1) velocity -> wrapped phase (Eq.1: u = v*pi/Venc) only if the input data are unwrapped velocities
        phi_w = wrap_pi((np.pi * vel[..., d]) / venc[d]).astype(np.float64)

        # 2) compute Laplacian(true phase) from wrapped phase via sin/cos
        sinw = np.sin(phi_w)
        cosw = np.cos(phi_w)
        lap_true = cosw * lap(sinw) - sinw * lap(cosw)

        # 3) laplacian of wrapped phase
        lap_w = lap(phi_w)

        # 4) n(r) via inverse Laplacian
        n_float = inv_lap(lap_true - lap_w) / two_pi
        n_int = np.rint(n_float).astype(np.int32)

        # 5) unwrap phase and back to velocity
        phi_u = phi_w + two_pi * n_int
        vel_unaliased[..., d] = (phi_u * venc[d] / np.pi).astype(np.float32)
        n_wraps[..., d] = n_int

    return vel_unaliased, n_wraps



import numpy as np
from background import _poly_exponent_list_3d, _build_design_matrix
from scipy.ndimage import gaussian_filter, median_filter


def residual_drift(v, m, rad):
    n, _, nz, nt, _ = v.shape
    x,y,z = np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n),
                        np.linspace(-1,1,nz),indexing='ij')
    B = _build_design_matrix(np.stack([x,y,z],-1).reshape(-1,3),
                             _poly_exponent_list_3d(3))
    outer = np.hypot(x,y).ravel()*(n-1)/2 > rad+2.1
    D = B[outer]
    Y = v.reshape(len(B),-1)[outer]
    mag = m.reshape(len(B),nt)[outer]
    wt = mag.mean(axis=1)**2
    # Temporal pooling of leverage suppresses coherent moving tissue.
    for it in range(4):
        H = D.T*wt
        beta = np.linalg.solve(H@D+np.eye(D.shape[1])*1e-4,H@Y)
        r = (Y-D@beta).reshape(-1,nt,3)*mag[...,None]
        scale = np.maximum(1.,np.median(abs(r),axis=(0,1))/.6745)
        d = np.max(abs(r)/np.maximum(scale,1),axis=(1,2))
        wt = mag.mean(axis=1)**2*np.minimum(1,3.2/np.maximum(d,.01))**4
    return v-(B@beta).reshape(v.shape), scale


def fuse(vel,mag,venc,rad):
    (a,sa),(b,sb) = [residual_drift(v,m,rad) for v,m in zip(vel,mag)]
    b, _ = unalias_velocity_laplacian_4d(b, venc[1], spacing_xyz=(1,1,1.4), dt=2)
    b = b.astype(float)
    # High range seed. Isolated bad shots or terminal phase jumps should
    # not set the wrap number for a voxel.
    guide = median_filter(b,size=(1,1,3,1,1),mode='reflect')
    guide[:,:,[0,-1]] = guide[:,:,[1,-2]]
    guide = gaussian_filter(guide,(.52,.52,.56,0,0))
    b += 2*venc[1]*np.rint((guide-b)/(2*venc[1]))
    a += 2*venc[0]*np.rint((b-a)/(2*venc[0]))
    da = sa / mag[0,...,None]
    db = sb / mag[1,...,None]
    v = a+(b-a)*(da**2/(da**2+db**2))
    for _ in range(2):
        z = median_filter(v,size=(1,1,3,1,1),mode='reflect')
        z[:,:,[0,-1]] = .35*z[:,:,[0,-1]] + .65*z[:,:,[1,-2]]
        g = gaussian_filter(z,(.44,.44,.62,0,0))
        b += 2*venc[1]*np.rint((g-b)/(2*venc[1]))
        a += 2*venc[0]*np.rint((.76*g+.24*b-a)/(2*venc[0]))
        qa = np.minimum(1,(4*da+.13*abs(g)+25)/(abs(a-g)+.01))**4 / da**2
        qb = np.minimum(1,(4*db+.13*abs(g)+25)/(abs(b-g)+.01))**4 / db**2
        v = (qa*a+qb*b)/(qa+qb)
        v = np.where(abs(v-g)>np.array([125,125,225]),g,v)
    return v,sa,a,b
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
def project(v, spacing, radius):
    from scipy.sparse import diags,eye,kron,hstack
    from scipy.sparse.linalg import spsolve
    n,_,nz,nt,_ = v.shape
    x,y = np.indices((n,n))-(n-1)/2
    r = np.hypot(x,y)*spacing[0]
    inside = np.repeat((r<radius).ravel(),nz)
    active = np.repeat((r<radius-spacing[0]).ravel(),nz).reshape(-1,nz)
    active[:,[0,-1]] = False
    # Central differences with soft constraint to allow truncation error.
    def derivative(n,d):
        return diags([-np.ones(n-1),np.ones(n-1)],[-1,1])/(2*d)
    D = derivative(n,spacing[0])
    Dz = derivative(nz,spacing[2])
    T = [kron(D,eye(n*nz)),kron(eye(n),kron(D,eye(nz))),kron(eye(n*n),Dz)]
    A = hstack([op.tocsr()[active.ravel()][:,inside] for op in T],format='csr')
    M = v.transpose(4,0,1,2,3).reshape(3,-1,nt)[:,inside].reshape(-1,nt)
    weight = np.repeat(np.minimum((radius-r[r<radius])/(1.7*spacing[0]),1.)**2,nz)
    B = A.multiply(np.concatenate([weight,weight,1.6*weight])).T.tocsr()
    M -= B@spsolve((A@B+.052*eye(A.shape[0])).tocsc(),A@M)
    v[r<radius] = M.reshape(3,-1,nz,nt).transpose(1,2,3,0)
    return v
