from pathlib import Path
f=Path("tissue.py")
s=f.read_text()
s=s[:s.index('    # Repeated')]+'''    # Minimize the expected data cost, including the diagonal variance
    # correction from the categorical tissue uncertainty at each voxel.
    import ctypes as ct
    solver = ct.CDLL('/workspace/sweep.so').sweep
    solver.argtypes = [ct.c_int]*5 + [ct.c_void_p]*7
    solver.restype = None
    def pad(v):
        return np.ascontiguousarray(np.pad(v,((0,0),(3,3),(3,3),(3,3)),mode='edge'),dtype='f')
    def predict(p):
        return (sig.T@p.reshape(5,-1)).reshape(y.shape)
    impulse = np.zeros((17,)*3,dtype='f')
    impulse[8,8,8] = 1
    kernel = gaussian_filter(gaussian_filter(impulse,psf),psf)[5:12,5:12,5:12].copy()
    usable = radius[roi[1:]] < 1.43
    prob[:,~usable]=0
    prob[0,~usable]=1
    field = pad(smooth(y-smooth(predict(prob),psf),psf))
    padded = pad(prob)
    indices = np.flatnonzero(np.pad(usable,3)).astype(np.int32)
    prec = 1/(np.mean(u*u,axis=(1,2,3))+.012**2)
    buffers = [indices,padded,pad(prior*.8),sig.copy(),prec.copy(),field,kernel]
    assert all(a.flags.c_contiguous and a.itemsize==4 for a in buffers)
    solver(*padded.shape[1:],len(y),len(indices),*[a.ctypes.data for a in buffers])
    prob = padded[:,3:-3,3:-3,3:-3]
    norm = np.linalg.norm(sig,2)**2
    shape = prob.shape
''' + s[s.index('    # Fit blurred'):]
s=s.replace('smooth(.25*prob+.75*hard','smooth(.75*prob+.25*hard').replace('33','95')
s=s.replace('depth = .58*envelope + .42*.66*core_rad','depth = .46*envelope + .22*.66*core_rad + .32*radius/8.6')
s=s.replace('logp = np.log(.0005+weights)','''logp = np.log(.000005+weights)
    logp[[1,3,4]] -= 10*np.maximum(0,depth-.81)
    logp[0] -= 4*np.maximum(0,.72-envelope)''')
f.write_text(s)
