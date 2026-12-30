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
    # Estimate constant coupling and gain, then interpolate and filter.
    D = np.vstack((pilot, aux)).T
    corrected = np.zeros_like(y)
    gain = np.ones_like(y)
    for i, ok in enumerate(valid):
        coeff = np.linalg.lstsq(D[ok], y[i,ok],rcond=None)[0]
        for _ in range(4):
            r = y[i] - D@coeff
            w = ok / np.maximum(1,abs(r)/10)
            coeff = np.linalg.solve(D.T@(D*w[:,None]), D.T@(w*y[i]))
        coeff[0] = coeff[0].clip(.5,1.55)
        gain[i] = coeff[0]
        sig = (y[i]-D@coeff)/coeff[0]
        mask = ok & (abs(sig)<35)
        idx = np.flatnonzero(mask)
        corrected[i] = np.interp(np.arange(len(sig)),idx,sig[mask])
    spec = np.fft.rfft(modes.T@corrected)
    spec[:,:16] = spec[:,161:] = 0.
    return modes@np.fft.irfft(spec), gain


'''
p.write_text(s[:a]+body+s[b:])
PY
