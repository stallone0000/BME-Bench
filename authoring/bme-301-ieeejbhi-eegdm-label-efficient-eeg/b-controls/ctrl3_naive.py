"""Control 3: decoupled-naive (static linear layer-0 mean inversion + pinv(maps) + simple shrinkage)."""

CLASSIFIER_EXT = '''    def fuse(self, tokens, maps, prototype):
        """Return a representation for the temporal decoder."""
        # Fit a cached simple linear regression from layer-0 mean tokens -> 50 Hz sensor voltage
        cache = getattr(LatentActivityReducer, "_naive_cache", None)
        if cache is None:
            from encoder import Encoder
            enc = Encoder()
            rng = np.random.default_rng(12345)
            n_tr = 32
            t = np.arange(1000) / 200.0
            X = np.zeros((n_tr, 8, 1000), dtype=np.float32)
            for b in range(n_tr):
                for c in range(8):
                    sig = rng.normal(0, 15, size=1000)
                    for _ in range(3):
                        tc = rng.uniform(0.2, 4.7)
                        amp = rng.uniform(-90, 90)
                        sig += amp * np.exp(-0.5 * ((t - tc) / 0.03) ** 2)
                    X[b, c] = np.clip(sig, -220, 220)
            tok_tr = enc(X)  # (n_tr, 3, 250, 2, 8, 8)
            # Layer 0 mean only: (n_tr*8*250, 8) + bias
            F = tok_tr[:, 0, :, 0, :, :].transpose(0, 2, 1, 3).reshape(-1, 8)
            F = np.concatenate([F, np.ones((F.shape[0], 1), dtype=np.float64)], axis=1)
            Y50 = X.reshape(n_tr, 8, 250, 4).mean(axis=-1).reshape(-1, 1)
            W = np.linalg.solve(F.T @ F + 1e-1 * np.eye(9), F.T @ Y50)
            cache = W
            LatentActivityReducer._naive_cache = cache

        B = tokens.shape[0]
        F = tokens[:, 0, :, 0, :, :].transpose(0, 2, 1, 3).reshape(-1, 8).astype(np.float64)
        F = np.concatenate([F, np.ones((F.shape[0], 1), dtype=np.float64)], axis=1)
        v50 = (F @ cache).reshape(B, 8, 250)
        # Naive pseudoinverse spatial unmixing ignoring drift/contact loss/artifacts
        pinv_m = np.linalg.pinv(maps)
        s50 = np.einsum("sc,bct->bst", pinv_m, v50)
        return s50.astype(np.float64)
'''

DECODER_SRC = '''import numpy as np

def reconstruct(features, maps, prototype):
    """Return two source time series per epoch in microvolts."""
    # Linear upsample from 50 Hz pool centers to 200 Hz + mild soft thresholding
    B = features.shape[0]
    xp = np.arange(250, dtype=np.float64) * 4.0 + 1.5
    xq = np.arange(1000, dtype=np.float64)
    out = np.zeros((B, 2, 1000), dtype=np.float64)
    for b in range(B):
        for s in range(2):
            sig = np.interp(xq, xp, features[b, s])
            # Simple noise gate
            thr = 12.0
            sig = np.sign(sig) * np.maximum(np.abs(sig) - thr, 0.0)
            out[b, s] = sig
    out = np.clip(out, -125.0, 125.0)
    return out.astype(np.float32)
'''
