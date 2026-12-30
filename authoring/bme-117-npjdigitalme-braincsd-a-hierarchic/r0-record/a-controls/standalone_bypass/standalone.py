import numpy as np
def estimate(signal,scan):
    design = np.column_stack([scan['basis'],scan['nuisance']])
    z = []
    for i in range(signal.shape[1]):
        keep = scan['valid'][:,i]
        beta = np.linalg.lstsq(design[keep],signal[keep,i],rcond=1e-3)[0]
        z.append(scan['basis']@beta[:scan['basis'].shape[1]])
    z = np.column_stack(z)
    return z,np.array([np.corrcoef(y.T) for y in [z,*np.split(z,5)]])

if __name__ == '__main__':
    # Demonstrate the independent entry point on its own scan.
    rng = np.random.default_rng(87)
    b = rng.normal(size=(200,60))
    h = rng.normal(size=(200,9))
    signal = b@rng.normal(size=(60,160)) + h@rng.normal(size=(9,160))
    z, corr = estimate(signal, dict(basis=b,nuisance=h,valid=rng.random(signal.shape)>.1))
    assert z.shape == signal.shape and corr.shape == (6,160,160)
    np.savez('prediction.npz',series=z,fc=corr)
