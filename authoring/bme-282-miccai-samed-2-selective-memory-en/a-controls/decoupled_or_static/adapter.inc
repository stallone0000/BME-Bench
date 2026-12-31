from scipy.ndimage import gaussian_filter, gaussian_filter1d

def decode(t, phase, features, hint, history):
    grad = gaussian_filter(features[0], (.95,1.18), order=(0,1),mode=('wrap','nearest'))
    ref = gaussian_filter1d(hint,1.4,mode='wrap')
    dist = np.arange(48)-ref[...,None]
    cost = np.stack([grad,-grad])+.003*dist**2
    r = gaussian_filter1d(cost.argmin(-1).astype(float),1.45,mode='wrap')
    r[0] = np.clip(r[0],4,40)
    r[1] = np.clip(r[1],r[0]+2.05,43)
    return r, float(-cost.min(-1).mean()*15)
