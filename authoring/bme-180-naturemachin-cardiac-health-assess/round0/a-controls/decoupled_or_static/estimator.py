import numpy as np
def reconstruct(y,ids,lost,ref):
    # Patient-specific static multivariate lead map with ridge stabilization.
    bank = ref.reshape(-1,13,200)
    a = bank[:,ids].transpose(0,2,1).reshape(-1,len(ids))
    b = bank[:,:12].transpose(0,2,1).reshape(-1,12)
    w = np.linalg.solve(a.T@a+0.05*np.eye(len(ids)),a.T@b)
    pred = w.T@y
    return pred/np.maximum(1,np.max(np.abs(pred),axis=(1,2),keepdims=True)/3.9)
