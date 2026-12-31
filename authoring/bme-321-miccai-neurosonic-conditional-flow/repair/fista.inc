    @staticmethod
    def align(p, w, d):
        import numpy as np
        from scipy.signal import find_peaks

        n = len(d)
        # Zero-pad far enough for exact linear convolution. The circular
        # embedding bounds the norm of the cropped causal operator.
        h = p['h']
        size = 1 << (n + h.shape[1] - 2).bit_length()
        gain = np.abs(np.fft.rfft(h, size)).max(axis=1, keepdims=True)
        gain = np.where(gain > 0, gain, 1.)
        h, w = h / gain, w / gain
        a, b, c = np.maximum(d, 0), 1-abs(d), np.maximum(-d, 0)
        for coeff in (a, b, c):
            coeff[[0, -1]] = 0.

        def forward(x):
            u = np.array([np.convolve(row, filt)[:n] for row, filt in zip(x, h)])
            return a*np.roll(u, 1, 1) + b*u + c*np.roll(u, -1, 1)

        def adjoint(y):
            r = np.roll(a*y, -1, 1) + b*y + np.roll(c*y, 1, 1)
            return np.array([np.convolve(row[::-1], filt)[:n][::-1]
                             for row, filt in zip(r, h)])

        # The warp has row sums <= 1. Its largest column sum bounds
        # its squared spectral norm. ||D2|| <= 4, with no circular joins.
        curvature, ridge, sparsity = .003, .00012, .00014
        warp_bound = (np.roll(a, -1) + b + np.roll(c, 1)).max()
        step = 1 / (warp_bound + 16*curvature + ridge)
        x = y = np.zeros_like(w)
        for it in range(180):
            bend = curvature * np.diff(y, 2, axis=1)
            grad = adjoint(forward(y)-w) + ridge*y + sparsity
            grad[:, :-2] += bend
            grad[:, 1:-1] -= 2*bend
            grad[:, 2:] += bend
            prev, x = x, (y-step*grad).clip(0, 1.3)
            y = x + (x-prev)*(it/(it+3))
        return x
