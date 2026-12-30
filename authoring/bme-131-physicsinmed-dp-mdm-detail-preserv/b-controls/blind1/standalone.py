import numpy as np
def reconstruct(train):
    k = train['y']
    z = np.fft.ifft2(np.fft.ifftshift(k,axes=(1,2)),axes=(1,2),norm='ortho')
    return (z*train['sens'].conj()).sum(-1), np.zeros((4,train['nav'].shape[1],3))
