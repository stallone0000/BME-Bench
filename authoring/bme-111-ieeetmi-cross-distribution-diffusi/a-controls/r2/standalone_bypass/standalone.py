"""Independent damped tomographic inversion. Does not patch the application."""
from scipy.sparse.linalg import lsqr
import numpy as np
from smoke import fixture


def reconstruct(data):
    n=int(data['n'])
    slices=[]
    for mat,values,valid in zip(data['rays'],data['y'],data['valid']):
        sol=lsqr(mat[valid.ravel()],values[valid],damp=.85,iter_lim=120)[0]
        slices.append(sol.reshape(n,n).clip(0,2.5)*data['mask'])
    return np.array(slices)


if __name__=='__main__':
    np.save('standalone.npy',reconstruct(fixture()))
