def tv_div(a):
    divergence = np.zeros_like(a)
    for axis in range(a.ndim):
        u = np.swapaxes(a,0,axis)
        v = np.swapaxes(divergence,0,axis)
        diff = np.diff(u,axis=0)
        diff /= np.maximum(1,np.abs(diff)/.002)
        v[:-1] += diff
        v[1:] -= diff
    return divergence
