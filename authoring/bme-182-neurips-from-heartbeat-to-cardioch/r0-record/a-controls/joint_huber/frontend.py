import numpy as np
from phantom import SIGN, pulse


def whiten(v, ar):
    w = v.copy()
    w[..., 1:] -= ar*v[..., :-1]
    w[..., 0] *= np.sqrt(1-ar**2)
    return w


def template(t, kind):
    if kind == 0:
        terms = [(1., 0., 4.6), (-.23, -10., 3.2), (-.36, 12., 4.7)]
    else:
        terms = [(.31, 0., 21.), (.055, -24., 14.)]
    y = dy = 0
    for a, mu, width in terms:
        z = (t-mu)/width
        g = a*np.exp(-.5*z**2)
        y = y+g
        dy = dy+g*z/width
    return y, dy


def measure(trace, calibration):
    ar = calibration['ar']
    gain = np.broadcast_to(SIGN * calibration['mv'], trace.shape[:2]).reshape(-1)
    present = np.isfinite(trace).any(-1).ravel()
    out = np.zeros((len(gain), 4))
    err = np.full_like(out, 1.e5)
    if not present.any():
        return out.reshape(*trace.shape[:2], 4), err.reshape(*trace.shape[:2], 4)
    y = trace.reshape(-1, 600)[present]/gain[present, None]
    sd = (calibration['sigma'] * np.sqrt(1-ar**2) / abs(gain[present]))[:, None]
    valid = np.isfinite(y)
    valid[:, 1:] &= valid[:, :-1].copy()
    t = np.arange(600)
    y = whiten(np.nan_to_num(y)-.11*np.exp(-.5*((t-512)/12.)**2), ar)
    u = np.linspace(-1, 1, 600)
    basis = whiten(np.stack([np.ones(600), u, np.cos(np.pi*u), np.sin(np.pi*u)]), ar)
    # Grid search for profiled pulse locations, then joint fit with baseline.
    a = np.zeros((len(y), 8))
    clocks = [(t+300)%600-300, t-calibration['tp']]
    for k, span in enumerate((23, 54)):
        grid = np.arange(-span, span+1, k+1)
        wave = whiten(pulse(clocks[k][None]-grid[:, None], k), ar)
        wave -= (wave@basis.T)@np.linalg.solve(basis@basis.T, basis)
        clipped = np.clip(y, -(.9-ar*.55), .9-ar*.55)
        num = (valid*clipped) @ wave.T
        den = valid.astype(float) @ (wave**2).T
        snr = num/np.sqrt(den+1.e-8)
        best = (snr-0.3*sd*(grid/(7+8*k))**2).argmax(-1)
        i = np.arange(len(y))
        a[:, k] = grid[best]
        a[:, 2+k] = np.log(np.clip(num[i, best]/(den[i, best]+1.e-7), .45, 1.8))

    j = np.empty((len(y), 8, 600))
    j[:, 4:] = basis
    prior = np.array([14., 32., .68, .8, .25, .18, .14, .14])**-2
    for it in range(6):
        for k, clock in enumerate(clocks):
            region = abs(clock) < (57+100*k)
            w, dw = template(clock[region]-a[:, k:k+1], k)
            ampl = np.exp(a[:, k+2:k+3])
            j[:, k] = j[:, k+2] = 0.
            j[:, k, region] = ampl*dw
            j[:, k+2, region] = ampl*w
        j[:, :4] = whiten(j[:, :4], ar)
        res = y-j[:, 2]-j[:, 3]-a[:, 4:]@basis
        weight = valid/np.maximum(1., (res/(sd*(4 if it == 0 else 2.8)))**2)
        jw = j*weight[:, None]
        lhs = jw @ j.swapaxes(1, 2) + np.eye(8)*prior*sd[:, None]**2
        rhs = (jw @ res[..., None])[..., 0]-sd**2*a*prior
        a += np.linalg.solve(lhs, rhs[..., None])[..., 0]
        a[:, 2:4] = np.clip(a[:, 2:4], -1.5, 1.5)
    uncertainty = np.sqrt(np.linalg.inv(lhs).diagonal(axis1=1, axis2=2)[:, :4])*sd
    out[present] = a[:, :4]
    err[present] = uncertainty
    shape = (*trace.shape[:2], 4)
    return out.reshape(shape), err.reshape(shape)
