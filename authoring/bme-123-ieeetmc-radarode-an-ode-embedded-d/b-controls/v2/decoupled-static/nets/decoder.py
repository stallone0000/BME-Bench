from torch import nn


class CNNLSTMDecoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, radar, quiet, kernel, count):
        # EDIT BELOW
        import numpy as np
        from scipy.signal import correlate
        # Naive matched filter using uncalibrated nominal K[0,0] and K[1,0]
        n = radar.shape[1]
        k0 = kernel[0, 0]
        k1 = kernel[1, 0]
        s0 = np.zeros(n, dtype=np.float64)
        s1 = np.zeros(n, dtype=np.float64)
        for i in range(50):
            s0 += correlate(radar[i], k0[i], mode="same")
            s1 += correlate(radar[i], k1[i], mode="same")
        e0 = float(np.sum(k0 * k0)) + 1e-12
        e1 = float(np.sum(k1 * k1)) + 1e-12
        return (s0 / e0, s1 / e1, n, count)
