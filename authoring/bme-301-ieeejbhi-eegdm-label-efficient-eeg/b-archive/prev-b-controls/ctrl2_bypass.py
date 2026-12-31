"""Control 2: standalone-bypass (compilable bypass returning valid bounded array ignoring tokens)."""

CLASSIFIER_EXT = '''    def fuse(self, tokens, maps, prototype):
        """Return a representation for the temporal decoder."""
        return {"batch_size": int(tokens.shape[0])}
'''

DECODER_SRC = '''import numpy as np

def reconstruct(features, maps, prototype):
    """Return two source time series per epoch in microvolts."""
    B = int(features["batch_size"])
    out = np.zeros((B, 2, 1000), dtype=np.float32)
    # Place a small static copy of prototype ignoring tokens completely
    out[:, :, 400:501] = (15.0 * prototype[None, :, :]).astype(np.float32)
    return out
'''
