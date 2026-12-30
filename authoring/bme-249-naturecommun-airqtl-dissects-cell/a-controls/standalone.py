"""Direct paired donor fit with ridge-regularized dosage effects."""
import numpy as np
def predict(y,dosage,counts,quality):
    m,p,d = dosage.shape
    z = np.add.reduceat(y,np.r_[0,counts.cumsum()[:-1]],axis=1)/counts
    x = dosage-dosage.mean(2,keepdims=True)
    w = np.linalg.solve(x@x.transpose(0,2,1)+4*np.eye(p),x)
    return z.reshape(m,2,d)@w.transpose(0,2,1)
