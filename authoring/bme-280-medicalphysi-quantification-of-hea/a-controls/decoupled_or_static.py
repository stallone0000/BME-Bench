
from scipy.ndimage import gaussian_filter as _filter

def recover(case):
    # Independent edge crossing followed by a rigid setup correction.
    h = case['hu']
    valid = np.isfinite(h[...,0])
    i = np.argmax(np.nan_to_num(h, nan=-1000.) < -500, axis=-1)
    delta = case['offset'][i]-.5
    dx,dy = np.median(case['bone'][0],axis=0)
    angle = np.arange(delta.shape[-1])*2*np.pi/delta.shape[-1]
    delta -= dx*np.cos(angle)+dy*np.sin(angle)
    def smooth(v):
        return _filter(v,(0,1.1,1.1),mode=('nearest','reflect','wrap'))
    return case['plan']+smooth(delta*valid)/smooth(valid.astype(float)).clip(.05)
