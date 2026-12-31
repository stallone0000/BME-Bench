import numpy as np

def predict(x, v, observed):
    A=x.reshape(-1,96)
    W=np.linalg.solve(A.T@A+30*np.eye(96),A.T@v.reshape(-1,2))
    return np.nan_to_num(observed-np.nanmedian(observed,-1,keepdims=True)).clip(-3,3)@W
