"""Multi-coil data consistency extension."""
import numpy as np
from physics import fft2c, ifft2c, im2row, row2im


def project(Krec, ksize, rank):
    """Complex patch subspace, with conjugate transpose on the right."""
    size_data = Krec.shape
    temp = im2row(Krec,ksize)
    size_temp = temp.shape
    A = np.reshape(temp,[size_temp[0],size_temp[1]*size_temp[2]],order = 'F')
    U,S,Vh = np.linalg.svd(A, full_matrices=False)
    A = (U[:,:rank] * S[:rank]) @ Vh[:rank]
    A = np.reshape(A,[size_temp[0],size_temp[1],size_temp[2]],order = 'F')
    return row2im(A,size_data,ksize)


# Editable implementation below
class Receiver:
    def __init__(self, scan, basis):
        self.scan = scan
        self.basis = basis

    def update(self, gen, sigma, step, stage, correct):
        """Supply phase parameters and acquired-sample gains."""
        return np.zeros((len(self.scan['nav']),3)), np.ones(gen.shape)
