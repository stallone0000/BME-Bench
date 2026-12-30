import numpy as np

def FFT2c(x):
    nb, nc, nx, ny = np.shape(x)
    x = np.fft.ifftshift(x, axes=2)
    x = np.transpose(x, [0, 1, 3, 2])
    x = np.fft.fft(x, axis=-1)
    x = np.transpose(x, [0, 1, 3, 2])
    x = np.fft.fftshift(x, axes=2) / np.sqrt(nx)
    x = np.fft.ifftshift(x, axes=3)
    x = np.fft.fft(x, axis=-1)
    x = np.fft.fftshift(x, axes=3) / np.sqrt(ny)
    return x


def IFFT2c(x):
    nb, nc, nx, ny = np.shape(x)
    x = np.fft.ifftshift(x, axes=2)
    x = np.transpose(x, [0, 1, 3, 2])
    x = np.fft.ifft(x, axis=-1)
    x = np.transpose(x, [0, 1, 3, 2])
    x = np.fft.fftshift(x, axes=2) * np.sqrt(nx)
    x = np.fft.ifftshift(x, axes=3)
    x = np.fft.ifft(x, axis=-1)
    x = np.fft.fftshift(x, axes=3) * np.sqrt(ny)
    return x


def fft(x):
    return FFT2c(x[None])[0]


def ifft(x):
    return IFFT2c(x[None])[0]


def orthogonal_csm(csm, z):
    Q_z = np.conj(csm) * z
    Q_z = np.sum(Q_z, 0)
    Q_z = np.expand_dims(Q_z, 0)
    Q_z = Q_z * csm
    return Q_z


def phase_field(labels, poses):
    h, w = labels.shape
    y, x = np.ogrid[:h, :w]
    dy, dx, angle = poses[labels.clip(min=0)].transpose(2, 0, 1)
    return np.exp(1j * (angle - 2*np.pi*((y-h//2)*dy/h + (x-w//2)*dx/w)))
