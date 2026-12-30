import numpy as np
from utils import fft, ifft


def dat2AtA(data, kernel_size):
    """Computes the calibration matrix from calibration data."""

    tmp = im2row(data, kernel_size)
    tsx, tsy, tsz = tmp.shape[:]
    A = np.reshape(tmp, (tsx, tsy * tsz), order="F")
    return np.dot(A.T.conj(), A)


def im2row(im, win_shape):
    """res = im2row(im, winSize)"""
    sx, sy, sz = im.shape[:]
    wx, wy = win_shape[:]
    sh = (sx - wx + 1) * (sy - wy + 1)
    res = np.zeros((sh, wx * wy, sz), dtype=im.dtype)

    count = 0
    for y in range(wy):
        for x in range(wx):

            res[:, count, :] = np.reshape(
                im[x : sx - wx + x + 1, y : sy - wy + y + 1, :], (sh, sz)
            )
            count += 1
    return res


def calibrate_single_coil(AtA, kernel_size, ncoils, coil, lamda, sampling=None):

    kx, ky = kernel_size[:]
    if sampling is None:
        sampling = np.ones((*kernel_size, ncoils))
    dummyK = np.zeros((kx, ky, ncoils))
    dummyK[int(kx / 2), int(ky / 2), coil] = 1

    idxY = np.where(dummyK)
    idxY_flat = np.sort(np.ravel_multi_index(idxY, dummyK.shape, order="F"))
    sampling[idxY] = 0
    idxA = np.where(sampling)
    idxA_flat = np.sort(np.ravel_multi_index(idxA, sampling.shape, order="F"))

    Aty = AtA[:, idxY_flat]
    Aty = Aty[idxA_flat]

    AtA0 = AtA[idxA_flat, :]
    AtA0 = AtA0[:, idxA_flat]

    kernel = np.zeros(sampling.size, dtype=AtA0.dtype)
    lamda = np.linalg.norm(AtA0) / AtA0.shape[0] * lamda
    rawkernel = np.linalg.solve(AtA0 + np.eye(AtA0.shape[0]) * lamda, Aty)

    kernel[idxA_flat] = rawkernel.squeeze()
    kernel = np.reshape(kernel, sampling.shape, order="F")

    return (kernel, rawkernel)


def calibrate(acs, kSize, lamda):
    nCoil = acs.shape[-1]
    AtA = dat2AtA(acs, kSize)
    kernel = np.zeros((nCoil, nCoil, *kSize), dtype="complex128")
    for c in range(nCoil):
        tmp, _ = calibrate_single_coil(
            AtA, kernel_size=kSize, ncoils=nCoil, coil=c, lamda=lamda
        )
        kernel[c] = np.transpose(tmp, [2, 0, 1])
    return kernel


class CalibrateRSC:
    def __init__(self, ksp, nacs, kSize=(5, 5)):
        nCoil, nX, nY = ksp.shape
        i, j = (nX-nacs)//2, (nY-nacs)//2
        acs = np.moveaxis(ksp[:, i:i+nacs, j:j+nacs], 0, -1)
        kernel = calibrate(acs, kSize, lamda=0.012)
        padded = np.zeros((nCoil, nCoil, nX, nY), complex)
        i, j = nX//2-kSize[0]//2, nY//2-kSize[1]//2
        padded[:, :, i:i+kSize[0], j:j+kSize[1]] = kernel[:, :, ::-1, ::-1]
        self.img_kernel = ifft(padded.reshape(-1, nX, nY)).reshape(padded.shape) * np.sqrt(nX*nY)

    def forward(self, ksp, input_type="kspace", output_type="kspace"):
        if input_type == "kspace":
            img = ifft(ksp)
        else:
            img = ksp  # input is image

        proj_img = np.sum(img[None] * self.img_kernel, axis=1) - img

        if output_type == "kspace":
            proj_img = fft(proj_img)

        return proj_img

    def adjoint(
        self, ksp, input_type="kspace", output_type="kspace"
    ):  # Adjoint operator
        if input_type == "kspace":
            img = ifft(ksp)
        else:
            img = ksp  # input is image

        proj_img = np.sum(img[:, None] * np.conj(self.img_kernel), axis=0) - img

        if output_type == "kspace":
            proj_img = fft(proj_img)

        return proj_img

    def normal(self, img):
        null_proj = np.sum(img[None] * self.img_kernel, axis=1) - img
        norm_proj = (
            np.sum(null_proj[:, None] * np.conj(self.img_kernel), axis=0) - null_proj
        )
        return norm_proj

    # EDIT BELOW
    def maps(self, scan):
        """Return calibrated complex receiver maps."""
        return scan.nominal.copy()
