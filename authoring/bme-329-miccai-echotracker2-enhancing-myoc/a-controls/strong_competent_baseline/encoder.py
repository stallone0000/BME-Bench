import numpy as np

def measure(c, radius):
    """Integrate matched diagonals in the pair volume and localize a mode."""
    t,n = c.shape[:2]
    flat = c.reshape(t,n,81,81)
    y,x = np.indices((9,9)).reshape(2,81)-4
    scores = []
    for j in range(-radius,radius+1):
        for i in range(-radius,radius+1):
            d = j*9+i
            w = np.exp(-((x-i*.5)**2+(y-j*.5)**2)/18)
            w *= (abs(x-i)<=4)&(abs(y-j)<=4)
            w = w[max(0,d):81+min(0,d)]
            diag = flat.diagonal(-d,axis1=2,axis2=3)
            scores.append(np.einsum('tnk,k->tn',diag,np.float32(w/w.sum())))
    v = np.stack(scores,-1)
    width = radius*2+1
    iy,ix = np.indices((width,width)).reshape(2,-1)-radius
    k = (v-.002*(ix**2+iy**2)).argmax(-1)[...,None]
    at = lambda idx: np.take_along_axis(v,idx,axis=2)[...,0]
    top = at(k)
    err = np.maximum(1-top,0)
    shifts = []
    for u,stride in [(ix,1),(iy,width)]:
        plus = at((k+stride)%v.shape[2])
        minus = at((k-stride)%v.shape[2])
        step = .5*(plus-minus)/np.maximum(2*top-plus-minus,.015)
        center = u[k[...,0]]
        shifts.append(center + np.clip(step,-.65,.65)*(abs(center)<radius))
    return np.stack(shifts,-1),err



def encode(iteration,level,link,patches_input):
    if iteration==0 and (level==0 or link!=1):
        return np.zeros((*patches_input.shape[:2],3))
    shift,err = measure(patches_input,3 if iteration<2 else 2)
    return np.concatenate([shift,err[...,None]],axis=-1)
