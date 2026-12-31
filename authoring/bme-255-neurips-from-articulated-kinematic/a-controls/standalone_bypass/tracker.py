from scipy.signal import savgol_filter

def reconstruct(pixels,enc,f,baseline,sigma):
    # Standalone proprioceptive reconstruction, nominal synchronous clocks.
    x = savgol_filter(enc,9,3,axis=0)[3:-3]
    x[:,:3] = np.clip(x[:,:3],[-40,-40,50],[40,40,125])
    x[:,3:6] /= np.maximum(1,np.linalg.norm(x[:,3:6],axis=1,keepdims=True)/2.499999)
    x[:,6] = np.clip(x[:,6],-1.2,1.2)
    x[:,7:] = np.clip(x[:,7:],0,.8)
    return x
