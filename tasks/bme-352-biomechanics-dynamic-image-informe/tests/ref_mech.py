"""Plane strain element kernel. All leading rows are independent trajectories."""
import numpy as np
import sympy as sp
from functools import lru_cache

class ufl:
    """Small symbolic backend for plane strain forms."""
    exp = staticmethod(sp.exp)
    Identity = staticmethod(sp.eye)
    grad = staticmethod(lambda u: u)
    as_tensor = staticmethod(sp.Matrix)
    det = staticmethod(sp.det)
    transpose = staticmethod(lambda x: x.T)
    tr = staticmethod(sp.trace)
    inv = staticmethod(lambda x: x.inv())
    inner = staticmethod(lambda x, y: sp.trace(x.T*y))
    sqrt = staticmethod(sp.sqrt)


class MechCoupledTumorVarf:
    def __init__(self, nu=.45, c=.65, H=1.5):
        self.nu, self.c, self.log_H_fixed = nu, c, np.log(H)

    def strain_energy(self, u, log_E):
        E_val = ufl.exp(log_E)
        mu = E_val / (2.0 * (1.0 + self.nu))
        K_bulk = E_val / (3.0 * (1.0 - 2.0 * self.nu))
        F2 = ufl.Identity(2) + ufl.grad(u)
        F = ufl.as_tensor([[F2[0, 0], F2[0, 1], 0.0],
                           [F2[1, 0], F2[1, 1], 0.0],
                           [0.0,       0.0,      1.0]])
        J = ufl.det(F)
        B = F * ufl.transpose(F)
        I1 = ufl.tr(B)
        I1_bar = J**(-2.0 / 3.0) * I1
        W = (mu / 2.0) * (I1_bar - 3.0) + (K_bulk / 2.0) * (J - 1.0)**2
        return W

    def first_piola_from_energy(self, u, log_E):
        P3 = self.first_piola_3x3(u, log_E)
        P2 = ufl.as_tensor([[P3[0, 0], P3[0, 1]],
                           [P3[1, 0], P3[1, 1]]])
        return P2

    def first_piola_3x3(self, u, log_E):
        E_val = ufl.exp(log_E)
        mu = E_val / (2.0 * (1.0 + self.nu))
        K_bulk = E_val / (3.0 * (1.0 - 2.0 * self.nu))
        F2 = ufl.Identity(2) + ufl.grad(u)
        F = ufl.as_tensor([[F2[0, 0], F2[0, 1], 0.0],
                           [F2[1, 0], F2[1, 1], 0.0],
                           [0.0,       0.0,      1.0]])
        J = ufl.det(F)
        B = F * ufl.transpose(F)
        I1 = ufl.tr(B)
        FinvT = ufl.transpose(ufl.inv(F))
        P_iso = mu * J**(-2.0/3.0) * (F - (1.0 / 3.0) * I1 * FinvT)
        P_vol = K_bulk * (J - 1.0) * J * FinvT
        return P_iso + P_vol

    def cauchy_from_P(self, P3, F3):
        J = ufl.det(F3)
        return (1.0 / J) * (P3 * ufl.transpose(F3))

    def von_mises_from_cauchy(self, T3):
        trT = ufl.tr(T3)
        s = T3 - (1.0 / 3.0) * trT * ufl.Identity(3)
        return ufl.sqrt((3.0 / 2.0) * ufl.inner(s, s))

    @lru_cache(None)
    def compile(self):
        a,b,c,d,e = sp.symbols("a b c d e")
        P = self.first_piola_3x3(sp.Matrix([[a,b],[c,d]]), e)
        return sp.lambdify((a,b,c,d,e), [P[i,j] for i,j in
            ((0,0),(0,1),(1,0),(1,1),(2,2))], "numpy", cse=True)

    def material(self, log_E):
        mu = np.exp(log_E) / (2*(1+self.nu))
        lam = 2*mu*self.nu/(1-2*self.nu)
        # Tangent at identity, projected onto the clamped displacement space.
        stiffness = (mu @ shear + lam @ bulk).reshape(-1, R, R)
        return log_E, mu, lam, np.linalg.inv(stiffness)

    def solve_mechanics(self, phi_func, mat, finite):
        log_E, mu, lam, compliance = mat
        gx, gy = phi_func @ X.T, phi_func @ Y.T
        def dual(x,y):
            return np.concatenate((x,y), axis=1)
        force = self.c * dual(gx @ W, gy @ W)
        solve = lambda f: (compliance @ f[...,None])[...,0]
        q = solve(force)
        def grad(q):
            return (q @ gradients).reshape(len(q),4,-1).transpose(1,0,2)
        if finite:
            piola = self.compile()
            for k in range(4):
                a,b,c,d = grad(q)
                A,B,C,D,Z = piola(a,b,c,d,log_E)
                if k == 3:
                    break
                # Pressure-like follower force and internal virtual work
                fx = (1+d)*gx-c*gy
                fy = (1+a)*gy-b*gx
                residual = self.c*dual(fx @ W, fy @ W) - dual(
                    A @ WX + B @ WY, C @ WX + D @ WY)
                q = q + solve(residual)
            a,d = 1+a,1+d
        else:
            a,b,c,d = grad(q)
            Z = lam*(a+d)
            A,D,B,C = Z+2*mu*a,Z+2*mu*d,mu*(b+c),mu*(b+c)
            a,d,b,c = 1.,1.,0.,0.
        J = a*d-b*c + np.zeros_like(mu)
        pressure = -(A*a+B*b+C*c+D*d+Z)/3.
        disp = (q.reshape(-1,2,R//2) @ V.T).transpose(0,2,1)
        return disp, (A,B,C,D,Z), J, pressure, (a,b,c,d)

    def __call__(self, u_old, state, log_D, log_G, dt):
        """Reference transport step (independent grader implementation)."""
        u_old = np.asarray(u_old, dtype=np.float64)
        nb = u_old.shape[0]
        _, _, Jst, pst, F = state
        shp = (nb, E)
        Jst = np.broadcast_to(np.asarray(Jst, dtype=np.float64), shp)
        pst = np.broadcast_to(np.asarray(pst, dtype=np.float64), shp)
        fa, fb, fc, fd = [np.broadcast_to(np.asarray(v, dtype=np.float64), shp) for v in F]
        det = fa*fd - fb*fc
        cxx = (fd*fd + fb*fb)/det**2
        cyy = (fc*fc + fa*fa)/det**2
        cxy = -(fd*fc + fb*fa)/det**2
        area = 2.0
        coef = area*Jst*np.exp(np.asarray(log_D, dtype=np.float64))*np.exp(-np.exp(self.log_H_fixed)*pst)
        w3 = np.concatenate((coef*cxx, coef*cyy, coef*cxy), axis=1)
        K = np.asarray(scatter.T @ w3.T).T.reshape(nb, N, N)
        m = area*(Jst @ lump)
        g = area*((Jst*np.exp(np.asarray(log_G, dtype=np.float64))) @ lump)
        A = K + np.einsum('bi,ij->bij', m/dt, np.eye(N))
        rhs = m*u_old/dt + g*u_old*(1.0 - u_old)
        q = np.linalg.solve(A, rhs[..., None])[..., 0]
        return np.clip(q, 0.0, 1.0)


# Uniform triangular mesh, one pair of right triangles per square
from scipy.sparse import csr_matrix
n, h = 8, 2.
N = n*n
diag = np.arange(N)
x,y = (diag%n)*h, (diag//n)*h
i = diag[(diag%n<n-1)&(diag//n<n-1)]
tri = np.vstack([np.stack([i,i+1,i+n],1), np.stack([i+n+1,i+n,i+1],1)])
E = len(tri)
lump = np.eye(N)[tri].mean(1)
sign = np.repeat([1.,-1.], E//2)[:,None]
X,Y = [sign*(np.eye(N)[tri[:,j]]-np.eye(N)[tri[:,0]])/h for j in (1,2)]
def products(A,B):
    return (A[:,:,None]*B[:,None,:]).reshape(E,-1)
scatter = csr_matrix(np.vstack([products(X,X),products(Y,Y),products(X,Y)+products(Y,X)]))
V = np.array([np.sin(j*np.pi*x/(h*(n-1)))*np.sin(k*np.pi*y/(h*(n-1)))
              for j in range(1,4) for k in range(1,4)]).T
V[(x==0)|(y==0)|(x==h*(n-1))|(y==h*(n-1))] = 0
R = 2*V.shape[1]
W,WX,WY = lump@V,X@V,Y@V
zero = np.zeros_like(WX)
U,L = np.hstack((WX,zero)),np.hstack((zero,WY))
S = np.hstack((WY,WX))
gradients = np.block([[WX.T,WY.T,zero.T,zero.T],[zero.T,zero.T,WX.T,WY.T]])
shear = 2*(products(U,U)+products(L,L))+products(S,S)
bulk = products(U+L,U+L)
physics = MechCoupledTumorVarf()
