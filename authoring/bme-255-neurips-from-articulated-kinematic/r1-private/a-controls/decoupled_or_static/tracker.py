from scipy.signal import savgol_filter

def reconstruct(pixels,enc,f,baseline,sigma):
    # Fit independent polynomial traces and estimate a constant calibration vector
    # from centered optical flow at the best common clock.
    flow = np.diff(stereo(enc,f,baseline),axis=0)
    n = len(pixels)
    measured = np.diff(pixels,axis=0)
    scores = [np.nanmedian(abs(flow[j:j+n-1]-measured)) for j in range(7)]
    start = np.argmin(scores)
    q = savgol_filter(enc,7,3,axis=0)[start:start+n].copy()
    for _ in range(5):
        trial = stereo(q[None]+np.vstack([np.zeros(9),np.eye(9)*1e-5])[:,None],f,baseline)
        r = (pixels-trial[0]).ravel()
        jac = ((trial[1:]-trial[0])/1e-5).reshape(9,-1)
        w = np.nan_to_num(1/(1+(r/3)**2))
        q += np.linalg.solve((jac*w)@jac.T+np.eye(9),jac@(w*np.nan_to_num(r)))
    q[:,:3] = np.clip(q[:,:3],[-40,-40,50],[40,40,125])
    q[:,3:6] /= np.maximum(1,np.linalg.norm(q[:,3:6],axis=1,keepdims=True)/2.499999)
    q[:,6] = np.clip(q[:,6],-1.2,1.2)
    q[:,7:] = np.clip(q[:,7:],0,.8)
    return q
