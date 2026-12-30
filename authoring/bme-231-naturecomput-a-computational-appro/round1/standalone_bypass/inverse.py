
"""Local cortical column. Public units are Hz, ms and pA."""
import numpy
from scipy import special as sp_spec

P_e = [-0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
        0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769]
P_i = [-0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
        0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385]


def get_fluct_regime_vars(Fe, Fi, Fe_ext, Fi_ext, W, Q_e, tau_e, E_e, Q_i, tau_i, E_i, g_L, C_m, E_L, N_tot, p_connect_e, p_connect_i, g, K_ext_e, K_ext_i):
    fe = (Fe + 1e-06) * (1.0 - g) * p_connect_e * N_tot + Fe_ext * K_ext_e
    fi = (Fi + 1e-06) * g * p_connect_i * N_tot + Fi_ext * K_ext_i
    mu_Ge, mu_Gi = (Q_e * tau_e * fe, Q_i * tau_i * fi)
    mu_G = g_L + mu_Ge + mu_Gi
    T_m = C_m / mu_G
    mu_V = (mu_Ge * E_e + mu_Gi * E_i + g_L * E_L - W) / mu_G
    U_e, U_i = (Q_e / mu_G * (E_e - mu_V), Q_i / mu_G * (E_i - mu_V))
    sigma_V = numpy.sqrt(fe * (U_e * tau_e) ** 2 / (2.0 * (tau_e + T_m)) + fi * (U_i * tau_i) ** 2 / (2.0 * (tau_i + T_m)))
    T_V_numerator = fe * (U_e * tau_e) ** 2 + fi * (U_i * tau_i) ** 2
    T_V_denominator = fe * (U_e * tau_e) ** 2 / (tau_e + T_m) + fi * (U_i * tau_i) ** 2 / (tau_i + T_m)
    T_V = T_V_numerator / T_V_denominator
    return (mu_V, sigma_V, T_V)


def threshold_func(muV, sigmaV, TvN, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9):
    muV0, DmuV0 = (-60.0, 10.0)
    sV0, DsV0 = (4.0, 6.0)
    TvN0, DTvN0 = (0.5, 1.0)
    V = (muV - muV0) / DmuV0
    S = (sigmaV - sV0) / DsV0
    T = (TvN - TvN0) / DTvN0
    return P0 + P1 * V + P2 * S + P3 * T + P4 * V ** 2 + P5 * S ** 2 + P6 * T ** 2 + P7 * V * S + P8 * V * T + P9 * S * T


def estimate_firing_rate(muV, sigmaV, Tv, Vthre):
    return sp_spec.erfc((Vthre - muV) / (numpy.sqrt(2) * sigmaV)) / (2 * Tv)

def TF(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = get_fluct_regime_vars(
        fe, fi, fe_ext, 0., W, 1.5, tau_e, 0., 5., tau_i, -80.,
        10., 200., E_L, 10000, 0.05, 0.05, 0.2, 400, 0)
    V_thre = threshold_func(mu_V, sigma_V, T_V*10./200., *P)
    V_thre *= 1e3
    return estimate_firing_rate(mu_V, sigma_V, T_V, V_thre)


def private_step(state, theta, drive):
    """Simultaneous 2.5 ms update. Each argument may contain broadcast arrays."""
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * .001, i * .001
    external = numpy.maximum(0., drive + tonic) * .001
    dE = (TF(E, I, external, W_e, P_e, -64., tau_e, tau_i) - E) / 20.
    dI = (TF(E, I, external, 0., P_i, -65., tau_e, tau_i) - I) / 20.
    dW = -W_e / 500. + b_e * E
    return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW



import numpy as np


def _tick(state, pools, pars, u, use, refill):
    x,y = pools
    e = state[0]
    released = x*(1-np.exp(-.0025*use*e))
    nxt = x-released+(1-x-y)*refill, np.exp(-2.5/12)*y+released
    return private_step(state,pars,u-.12*e*(1-x)),nxt


def _condition(d, pars, record):
    # Leading dimension indexes simultaneous parameter perturbations.
    v = d['drive'].reshape(-1,*d['drive'].shape[-2:])
    initial = d['initial'].reshape(-1,v.shape[1],3)
    use = d['use'].ravel()
    refill = 1-np.exp(-2.5/d['recovery'].ravel())
    pools = (1.,0.)
    logs = []
    for j in range(v.shape[1]):
        e,i,w = initial[:,j].T
        if j:
            w = .18*w+.82*state[2]
        state = (e,i,w)
        for k,u in enumerate(v[:,j].T):
            state,pools = _tick(state,pools,pars,u,use,refill)
            if record and k%2:
                logs.append(np.stack(state[:2],-1))
    if record:
        return np.log1p(np.stack(logs,2))
    return state[2],pools


def _fit(d):
    b,n,r,m,_ = d['obs'].shape
    p = b*n//2
    h = r*m*2
    inv = np.linalg.inv(d['color'])
    readout = (inv@d['sensor']).reshape(p,2,r,2,2)
    obs = (d['obs']@inv.swapaxes(-2,-1)).reshape(p,-1)
    good = np.isfinite(obs)
    target = np.nan_to_num(obs)
    leak = d['leak'].reshape(p,2,r*m,1)
    base = np.repeat(d['mean'],n,axis=0)
    scale = np.repeat(d['spread'],n,axis=0)
    bumps = np.vstack([np.zeros(4),np.eye(4)])[:,None,:]*1e-5
    # One pair block has ten source variables and four nuisance
    # coefficients per epoch on each of its two detector heads.
    drift = np.repeat(d['drift'],n//2)
    trend = np.stack([1.6*np.ones(m),.95*np.linspace(-1,1,m)],1)
    nuisance = np.einsum('ij,kl,tu->itljku',np.eye(2*r),np.eye(2),trend).reshape(2*h,-1)
    dim = 10+8*r
    J = np.empty((p,2*h,dim))
    J[:,:,10:] = nuisance*drift[:,None,None]
    def compute(x):
        z = x[:,:10].reshape(-1,5)
        pars = base+scale*np.tanh(.7*(z[None,:,:4]+bumps))
        logs = _condition(d,np.moveaxis(pars,-1,0),True)
        a = np.tanh(.7*z[:,4])
        gain = (1+.20*a)[:,None,None]
        signal = (logs[0]*gain).reshape(p,2,r*m,2)
        deriv = np.empty((5,2*p,r*m,2))
        deriv[:4] = (logs[1:]-logs[:1])*1e5*gain
        deriv[4] = logs[0]*(.14*(1-a*a))[:,None,None]
        deriv = deriv.transpose(1,2,3,0).reshape(p,2,r*m,2,5)
        raw = signal*(1-leak)+signal[:,::-1]*leak
        pred = (raw.reshape(p,2,r,m,2)@readout.swapaxes(-1,-2)).reshape(p,2*h)
        for j in range(2):
            local = deriv[:,j,None]*np.where(np.arange(2)[None,:,None,None]==j,
                                             1-leak,leak)[...,None]
            J[:,:,5*j:5*j+5] = (readout[:,:,:,None]@local.reshape(p,2,r,m,2,5)).reshape(p,-1,5)
        return pred+(x[:,10:]@nuisance.T)*drift[:,None]-target

    q = float(d['nugget'])
    F = np.einsum('bnk,ij->bnikj',d['basis']*np.sqrt(1-q*q),np.eye(5)).reshape(b,5*n,-1)
    Ft = F.swapaxes(1,2)
    x = np.zeros((p,dim))
    for it in range(16):
        e = compute(x)
        c = max(2.7,16.*.64**it)
        w = good/(1+(e/c)**2)
        trans = J.swapaxes(1,2)*w[:,None,:]
        H = trans@J + np.eye(dim)
        g = (trans@e[...,None])[...,0]+x
        # Start with a relaxed regional prior then restore the full
        # atlas covariance. Eliminate all pair blocks before the atlas.
        strength = min(1.,.08*2**it)
        precision = strength/(q*q)
        H[:,:10,:10] += (precision-1)*np.eye(10)
        g[:,:10] += (precision-1)*x[:,:10]
        damp = max(.0002,.07*.35**it)
        H += np.eye(dim)*(damp*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
        D = np.linalg.inv(H)
        step = -(D@g[...,None])[...,0]
        raw = (x[:,:10]+step[:,:10]).reshape(b,-1,1)
        DL = D[:,:,:10]@F.reshape(p,10,-1)
        small = strength*np.eye(F.shape[2])+precision*(Ft@(F-precision*DL[:,:10].reshape(F.shape)))
        coef = np.linalg.solve(small,precision*(Ft@raw))
        step += precision*(DL.reshape(b,-1,F.shape[2])@coef).reshape(p,dim)
        x += step/np.maximum(1.,np.max(np.abs(step[:,:10]),1,keepdims=True)/1.35)
    return (base+scale*np.tanh(.7*x[:,:10].reshape(-1,5)[:,:4])).reshape(b,n,4)


def identify(batch):
    return np.concatenate([_fit({k:v[j:j+16] if v.ndim else v for k,v in batch.items()})
                           for j in range(0,len(batch['mean']),16)])
