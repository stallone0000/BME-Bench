import numpy as np
def reconstruct(signal,scan):
    b=scan['basis']
    x=b@np.linalg.pinv(b)@signal
    c=np.stack([np.corrcoef(y.T) for y in [x,*np.split(x,5)]])
    return x,c,c,c

if __name__=='__main__':
    rng=np.random.default_rng(511)
    pred=reconstruct(rng.normal(size=(200,160)),dict(basis=rng.normal(size=(200,60))))
    assert all(np.isfinite(a).all() for a in pred)
    np.savez('/workspace/predictions.npz',*pred)
