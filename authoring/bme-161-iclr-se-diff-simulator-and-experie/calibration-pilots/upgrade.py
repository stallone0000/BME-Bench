from pathlib import Path
s=Path('initial.py').read_text().replace('from scipy.signal import lfilter','from scipy.signal import lfilter\nfrom scipy.ndimage import uniform_filter1d, maximum_filter1d')
s=s[:s.index('def normal')] + '''def normal(x, y, w):
    # Remove the weighted constant from each differenced trace by a rank-one update.
    xtw = (w[..., None]*x).swapaxes(-1,-2)
    inv = 1/np.maximum(w.sum(-1,keepdims=True),1e-14)
    mean = xtw.sum(-1,keepdims=True)
    c = mean*inv[...,None]
    return (xtw @ x - c @ mean.swapaxes(-1,-2),
            xtw @ y - c * (w[...,None,:] @ y), w*inv)


''' + s[s.index('def fit'):]
s=s.replace('    nuisance = np.ones((y.shape[-1],1))\n','').replace('weights,nuisance','weights')
s=s.replace('range(10):','range(8):').replace('if step == 9','if step == 7')
s=s[:s.index('        res =')] + '''        res = y - estimate.swapaxes(1,2)
        z = np.abs((res-(elim*res).sum(-1,keepdims=True))/std)
        if step < 3:
            robust = 1/(1+(z/(6-step))**2)
        else:
            # A contaminated patch can have plausible individual increments.
            # Reject clusters together, retaining isolated clean QRS slopes.
            density = uniform_filter1d((z>3.5).astype(float),9,axis=-1)
            burst = maximum_filter1d(density,7,axis=-1) > .36
            robust = (~burst)/(1+(z/4.5)**6)
    return (*p,gains[:,:5],gains[:,5:])
'''
Path('inverse.py').write_text(s)
