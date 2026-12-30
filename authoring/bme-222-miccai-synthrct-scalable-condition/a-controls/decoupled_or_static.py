    def calibrate(self, scan):
        return scan["raw"].copy()

    def residual(self, canvas):
        return torch.zeros_like(canvas[:, :3])

    def predict(self, merged, ct, lung, code, query, spacing):
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(np.einsum('qt,tcdhw->qcdhw',query@np.linalg.pinv(code),merged),(0,0,1,1,1))
