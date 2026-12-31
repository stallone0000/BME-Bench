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
        for iteration in range(5):
            active = binary_dilation((base>.14).reshape(shape)).ravel() if iteration<2 else base>.012
            base[~active] = diff[~active] = 0
            keep = np.where(active)[0]
            m = len(keep)
            # Joint solve for the common anatomy, half difference and shot parameters.
            values,partials,warps = [],[],[]
            for i,p in enumerate(state):
                x = base+self.sign[i]*diff
                v,J = evaluate(x.reshape(shape),p,grid,center)
                values.append(v)
                if i:
                    partials.append(J)
                a = pull(p,center)
                T = build_trilinear_interpolation_matrix(shape,a).tocsr()[:,keep]
                phase = np.exp(1j*(p[6]+grid@p[7:]))
                warps.append(T.multiply(phase[:,None]))
            W = sp.vstack(warps,format='csr')
            P = sp.vstack([sp.csr_matrix((N,70)),sp.block_diag(partials)],format='csr')
            design = sp.hstack((W,W.multiply(self.sign.repeat(N)[:,None]),P),format='csr')
            design.eliminate_zeros()
            # Scale the state columns using their Fisher diagonals.
            scales = np.ones(design.shape[1])
            scales[2*m:] = 1/np.sqrt(np.asarray(abs(P).power(2).sum(0)).ravel()*.25+1e-8)
            A = design.multiply(scales).tocsr()
            AT = A.conj().T.tocsr()
            e = np.concatenate(values)
            rhs = (AT@(b.ravel()-G@e)).real
            # Weak tissue-dependent perfusion prior plus spatial continuity.
            h = self.noise**2
            # Estimate tissue-dependent contrast from this study. Marginalize
            # the regression coefficients, leaving a sparse plus low-rank penalty.
            R = h*(48000*L[keep][:,keep]+sp.eye(m)*390000)
            x = base[keep]
            sup = (base>.38).reshape(shape)
            depth = gaussian_filter(sup.astype(float),1.35).ravel()[keep]
            core = np.clip((depth-.66)*4.2,0,1)
            rim = np.clip((.84-depth)*6,0,1)
            tissue = np.clip((x-.7)*4,0,1)
            high = np.clip((x-.84)*6,0,1)
            features = np.column_stack([x,x*core,x*rim,x*tissue,x*high,x*tissue*core,
                                        x*rim*tissue,x*core**2,x*depth**2,
                                        x[:,None]*grid[keep]/6])
            rf = R@features
            fac = np.linalg.solve(features.T@rf+np.eye(features.shape[1])*1.2,rf.T)
            def penalty(u):
                return R@u-rf@(fac@u)
            rhs[m:2*m] -= penalty(diff[keep]-.009*base[keep])
            def mul(u):
                w = (AT@(G@(A@u))).real
                w[m:2*m] += penalty(u[m:2*m])
                return w+1e-6*u
            step = cg(LinearOperator((len(rhs),)*2,matvec=mul,dtype=float),
                      rhs,rtol=1e-5,maxiter=50)[0]*scales
            base[~active] = diff[~active] = 0
            base[keep] += step[:m]
            diff[keep] += step[m:2*m]
            state[1:] += step[2*m:].reshape(7,10)
        return np.stack([base-diff,base+diff]).reshape(2,*shape).clip(0),state
