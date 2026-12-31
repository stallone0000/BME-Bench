import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, LinearOperator, spsolve
from scipy.ndimage import gaussian_filter, binary_dilation
from scipy.spatial.transform import Rotation
from .mrop import SenseOP, MotionCompensatedSenseOP
from ..math.rigid_transform import build_trilinear_interpolation_matrix


def normal(maps, mask):
    # Each displaced copy contributes a diagonal times a periodic shift.
    shape = mask.shape
    psf = np.fft.ifftn(np.fft.ifftshift(mask))
    index = np.arange(mask.size).reshape(shape)
    s = maps.reshape(len(maps), -1)
    row = index.ravel()
    result = []
    for shift in np.argwhere(abs(psf)>1e-9):
        col = np.roll(index, shift, (0,1,2)).ravel()
        val = psf[tuple(shift)]*(s.conj()*s[:,col]).sum(0)
        result.append(sp.csr_matrix((val,(row,col)),shape=(row.size,row.size)))
    return sum(result)


def pull(p, center):
    a = np.eye(4)
    a[:3,:3] = Rotation.from_rotvec(p[:3]).as_matrix().T
    a[:3,3] = center-a[:3,:3]@(center+p[3:6])
    return a


def evaluate(image, p, grid, center):
    # Differentiate the pull interpolant within each cell, including
    # partial cells along the outside faces.
    a = pull(p,center)
    basis = np.column_stack((np.ones(len(grid)),grid))
    phase = np.exp(1j*(basis@p[6:]))
    pos = (grid-p[3:6])@a[:3,:3].T + center
    low = np.floor(pos).astype(int)
    x,y,z = (pos-low).T
    low = np.clip(low+2,0,np.array(image.shape)+2)
    pad = np.pad(image,2)
    i,j,k = low.T
    def plane(dx):
        u = pad[i+dx,j,k]
        v = pad[i+dx,j+1,k]
        du = pad[i+dx,j,k+1]-u
        dv = pad[i+dx,j+1,k+1]-v
        u = u+z*du
        v = v+z*dv
        return u+y*(v-u), v-u, du+y*(dv-du)
    l,ly,lz = plane(0)
    h,hy,hz = plane(1)
    value = (l+x*(h-l))*phase
    grad = np.column_stack((h-l,ly+x*(hy-ly),lz+x*(hz-lz)))
    jac = np.empty((len(grid),10),complex)
    for d in range(3):
        step = p.copy()
        step[d] += 1e-6
        da = (pull(step,center)-a)/1e-6
        delta = (grid+center)@da[:3,:3].T+da[:3,3]
        jac[:,d] = phase*(grad*delta).sum(1)
    jac[:,3:6] = -phase[:,None]*(grad@a[:3,:3])
    jac[:,6:] = 1j*value[:,None]*basis
    return value,jac


def register(template, target, grid, center):
    p = np.zeros(10)
    p[6] = np.angle(np.vdot(template.ravel(),target))
    for blur,n in ((.8,6),(0,7)):
        ref = gaussian_filter(template,blur)
        obs = gaussian_filter(target.reshape(ref.shape),blur).ravel()
        for _ in range(n):
            v,J = evaluate(ref,p,grid,center)
            # Free intensity factor for the other contrast
            gain = np.vdot(v,obs).real / np.vdot(v,v).real
            J = np.column_stack((gain*J,v))
            delta = np.linalg.solve((J.conj().T@J).real+np.eye(11)*1e-6,
                                    (J.conj().T@(obs-gain*v)).real)[:10]
            p += delta
            if np.linalg.norm(delta)<1e-5:
                break
    return p


def gradient(shape):
    idx = np.arange(np.prod(shape)).reshape(shape)
    pairs = []
    for d in range(3):
        v = idx.swapaxes(0,d)
        pairs.append(np.stack((v[:-1].ravel(),v[1:].ravel())))
    a,b = np.concatenate(pairs,axis=1)
    m = sp.coo_matrix((np.tile([1.,-1.],len(a)),
                       (np.arange(len(a)).repeat(2),np.column_stack((a,b)).ravel())),
                      shape=(len(a),idx.size)).tocsr()
    return m


class ASL:
    def __init__(self, maps, mask, condition, sigma):
        self.shape = maps.shape[1:]
        self.center = (np.array(self.shape)-1)/2
        self.grid = np.indices(self.shape).reshape(3,-1).T-self.center
        self.sign = 2*condition-1
        self.gram = [normal(maps,m) for m in mask.transpose(3,0,1,2)]
        self.noise = sigma

    def reconstruct(self, adjoint):
        shape,grid,center = self.shape,self.grid,self.center
        b = adjoint.reshape(-1,8).T.copy()
        N = len(grid)
        nav = np.array([spsolve(g+.00006*sp.eye(N),r) for g,r in zip(self.gram,b)])
        tag = nav[0].real.clip(0).reshape(shape)
        tag[tag<.029] = 0
        state = np.zeros((8,10))
        for i in range(1,8):
            state[i] = register(tag,nav[i],grid,center)
        base = tag.ravel().copy()
        diff = .009*base
        G = sp.block_diag(self.gram,format='csr')
        grad = gradient(shape)
        L = grad.T@grad
        # Alternating regularized inversion and exact data-space parameter fits.
        # Retain a support margin during the first iteration.
        for iteration in range(4):
            active = binary_dilation((base>.14).reshape(shape)).ravel() if iteration<2 else base>.012
            keep = np.where(active)[0]
            m = len(keep)
            warps = []
            for i,p in enumerate(state):
                T = build_trilinear_interpolation_matrix(shape,pull(p,center)).tocsr()[:,keep]
                phase = np.exp(1j*(p[6]+grid@p[7:]))
                warps.append(T.multiply(phase[:,None]))
            W = sp.vstack(warps,format='csr')
            A = sp.hstack((W,W.multiply(self.sign.repeat(N)[:,None])),format='csr')
            AT = A.conj().T.tocsr()
            R = self.noise**2*(88000*L[keep][:,keep]+sp.eye(m)*85000)
            def mul(u):
                w = (AT@(G@(A@u))).real
                w[m:] += R@u[m:]
                return w+1e-5*u
            rhs = (AT@b.ravel()).real
            rhs[m:] += R@(.009*base[keep])
            sol = cg(LinearOperator((len(rhs),)*2,matvec=mul,dtype=float),
                     rhs,rtol=1e-7,maxiter=100)[0]
            base[:] = diff[:] = 0.
            base[keep],diff[keep] = sol[:m],sol[m:]
            if iteration == 3:
                break
            for i in range(1,8):
                g = self.gram[i]
                image = (base+self.sign[i]*diff).reshape(shape)
                for _ in range(4):
                    v,J = evaluate(image,state[i],grid,center)
                    h = (J.conj().T@(g@J)).real
                    step = np.linalg.solve(h+np.eye(10)*1e-6,(J.conj().T@(b[i]-g@v)).real)
                    state[i] += step
                    if np.linalg.norm(step)<1e-6:
                        break
        return np.stack([base-diff,base+diff]).reshape(2,*shape).clip(0),state
