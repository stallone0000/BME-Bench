
def invert(spectra,hertz,lengths,data,sigma):
    # Estimate the two fractions jointly with smoothness but assume perfect calibration.
    v,d,n = lengths.shape
    L = lengths.reshape(-1,n)
    basis = (spectra[1:]-spectra[0]).reshape(2,-1).T
    y = (data.reshape(v*d,-1)-L.sum(1)[:,None]*spectra[0].ravel()).ravel()
    valid = sigma.ravel()>0
    A = np.kron(L,basis)[valid]/sigma.ravel()[valid,None]
    y = y[valid]/sigma.ravel()[valid]
    side = int(np.sqrt(n))
    delta = np.diff(np.eye(side),axis=0)
    D = np.kron(np.vstack([np.kron(np.eye(side),delta),np.kron(delta,np.eye(side))]),np.eye(2))
    x = np.linalg.solve(A.T@A + 110*D.T@D + 10*np.eye(n*2),A.T@y)
    u = np.maximum(x.reshape(n,2),0)
    return u/np.maximum(1,u.sum(1,keepdims=True))
