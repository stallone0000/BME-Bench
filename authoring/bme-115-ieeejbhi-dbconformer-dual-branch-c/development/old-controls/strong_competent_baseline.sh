#!/bin/bash
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path
d = Path("decoder.py")
d.write_text(d.read_text().replace('return x_fused, out','return x_temporal, attn_weights[:,:,0], out'))
p = Path("alignment.py")
s = p.read_text().replace('return x, gain, x.copy()', '''values, U = np.linalg.eigh(self.R+np.eye(20))
        return x, gain, ((U* (1/np.sqrt(values)))@U.T)@x''')
a, b = s.index('    return np.zeros_like(y)'), s.index('class Stream')
body = '''
    # Alternating robust contact calibration and global band-limited
    # weighted source inversion. Whiten heteroscedastic measurements.
    k = len(basis)
    s = np.zeros((modes.shape[1], y.shape[1]))
    x = modes@s
    g = np.ones_like(x)
    pickup = np.zeros_like(x)
    aux_design = (aux[:,None,:]*basis).reshape(2*k,-1)
    d = np.broadcast_to(aux_design, (len(y), 2*k, y.shape[1]))
    prior = np.repeat([22., 25., 25.], k)
    mean = np.repeat([1., 0., 0.], k)
    hz = np.fft.rfftfreq(len(pilot), 1/256)
    keep = (hz>=4)&(hz<=40)
    def project(a):
        return np.fft.irfft(np.fft.rfft(a)*keep)
    # Frequency-dependent regularization for a colored motor background.
    reg = 1/(1800/(hz+1)**1.75+1600*np.exp(-.5*((hz-11)/2.4)**2)+400*np.exp(-.5*((hz-22)/4.5)**2))
    # Graduated Cauchy regression, with finer influence as the field improves.
    for j in range(32):
        residual = y-g*(x+pilot)-pickup
        scale = np.sqrt((10*.74**j)**2+sigma**2)
        weights = valid / (scale**2*(1+(residual/(2.3*scale))**2))
        design = np.concatenate([(x+pilot)[:,None,:]*basis,d],1)
        dw = design*weights[:,None,:]
        rhs = (dw@y[...,None]).squeeze(-1) + prior*mean
        H = dw@design.transpose(0,2,1)+np.diag(prior)
        beta = np.linalg.solve(H,rhs[...,None]).squeeze(-1)
        g = np.clip(beta[:,:k],.5,1.55)@basis
        pickup = beta[:,k:]@aux_design
        # Conjugate gradients on the full masked spatial/temporal normal equations.
        precision = g*g*weights
        A = modes.T@np.diag(precision.mean(1))@modes + .004*np.eye(len(s))
        inv = np.linalg.inv(A)
        def h(a):
            return project(modes.T@(precision*(modes@a)))+np.fft.irfft(np.fft.rfft(a)*keep*reg)
        r = project(modes.T@(weights*g*(y-pickup-g*pilot)))-h(s)
        z = inv@r
        p = z.copy()
        rz = np.sum(z*r)
        for it in range(14):
            if rz < 1e-12:
                break
            hp = h(p)
            alpha = rz/np.sum(p*hp)
            s += alpha*p
            r -= alpha*hp
            z = inv@r
            next_rz = np.sum(r*z)
            p = z+p*(next_rz/rz)
            rz = next_rz
        x = modes@project(s)
    return x/max(1.,np.max(abs(x))/99.),g


'''
p.write_text(s[:a]+body+s[b:])
PY
