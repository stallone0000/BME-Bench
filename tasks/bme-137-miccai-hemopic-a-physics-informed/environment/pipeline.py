"""Fixed reporting layer. All reported maps and states come from the two extensions."""
import numpy as np
from core.preprocessing import recover_input
from core.roi_fit import fit_scan
from models.models_windkessel import windkessel_outflow_from_r_tau
from models.models_tracer import tracer_update


def report(data):
    arterial = recover_input(data)
    p = fit_scan(data, arterial)
    B, R, _, T = data['scan'].shape
    if not isinstance(arterial, np.ndarray) or arterial.shape != (B, T):
        raise ValueError('input shape')
    if not isinstance(p, np.ndarray) or p.shape != (B, R, 7):
        raise ValueError('regional shape')
    t = np.arange(T, dtype=float) * data['dt']
    flow, v, tau, amp, delay, share, blood = np.moveaxis(p,-1,0)
    grid = np.arange(T)
    source = np.empty((B,R,T))
    for b in range(B):
        x = grid-delay[b,:,None]
        a = np.interp(x, grid, arterial[b], left=0)
        late = np.interp(x-data['lag'][b,:,None], grid, arterial[b], left=0)
        source[b] = amp[b,:,None]*((1-share[b,:,None])*a+share[b,:,None]*late)
    f = flow/60
    fin = f[...,None,None]
    q = windkessel_outflow_from_r_tau(t, fin, 1., tau[...,None,None], data['reset'][:,None]*fin)
    states = tracer_update(q, source[:,:,None,:], v[...,None], f[...,None], data['dt'], 0.02)
    cbf = 60*q[:,:,0,-max(3,T//5):].mean(-1)
    maps = np.stack([cbf,v,60*v/cbf],axis=-1)
    return dict(arterial=arterial, parameters=p, states=states, maps=maps)
