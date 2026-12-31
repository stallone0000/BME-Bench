from pathlib import Path
a=Path(__file__).parent
src=(a.parents[1]/'tasks'/a.name/'solution/extension.inc').read_text()
c=a/'a-controls'
(c/'standalone.py').write_text('import numpy as np\nclass pipenet:\n'+src)
base=src[:src.index('def gain_fit')]
profile=src[src.index('def init_tissue'):src.index('def invert')]
(c/'decoupled_or_static.inc').write_text(base+profile+'''
def invert(y,b,x,sigma,spectra):
    v,t,m = y.shape
    low = (b>0)&(b<=100)
    mask = np.isfinite(y)
    g = np.ones_like(y)
    raw = np.nan_to_num(y)
    f,d = init_tissue(raw,g,b,mask,sigma)
    z = np.nanmedian(np.where(mask.any(1,keepdims=True),y,.8),axis=1,keepdims=True)
    target = (z-(1-f)*np.exp(-d*b/1000))/np.maximum(f,1e-8)
    w = search(target[:,:,low],mask[:,:,low].sum(1,keepdims=True),spectra[:,:,:low.sum()])
    return f.ravel(),d.ravel(),np.repeat(w,t,axis=1),g
''')
strong=base+'''
def gain_fit(raw, signal, valid, x, noise, old=None):
    """Spatial robust locally linear calibration per shot with edge correction."""
    from scipy.ndimage import gaussian_filter1d
    def filt(z):
        return gaussian_filter1d(z, max(1,len(x)*.014),axis=0,mode='constant',truncate=3.)
    X = x[:,None,None]
    gain = np.ones_like(raw) if old is None else old
    for i in range(4):
        residual = raw-signal*gain
        w = valid*np.minimum(1,1.5*noise/np.maximum(abs(residual),1e-10))
        sw = w*signal**2
        sy = w*signal*(raw-signal)
        a,b,c = filt(sw),filt(X*sw),filt(X**2*sw)
        r,s = filt(sy),filt(X*sy)
        gain = 1 + ((c-X*b)*r+(X*a-b)*s)/np.maximum(a*c-b*b,1e-12)
        gain = gain.clip(.45,1.55)
    return gain


'''+src[src.index('def init_tissue'):]
strong=strong.replace("gain_fit(raw,pred,valid,x,sigma)", "gain_fit(raw,pred,valid,x,sigma,g)")
(c/'strong_competent_baseline.inc').write_text(strong)
# Joint solver with a phase-independent likelihood conditional on the shared network.
unregularized=src[:src.index('    w = refine_cycle(')]+'    return f.ravel(), d.ravel(), w, g\n'
(c/'per_phase_ml.inc').write_text(unregularized)
