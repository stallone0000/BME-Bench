from types import SimpleNamespace
import numpy as np
from models.ERPFeatures import Model

if __name__ == '__main__':
    rng = np.random.default_rng(5)
    m = Model(SimpleNamespace(task_name='paired', seq_len=200, pred_len=0, sampling_rate=200))
    def field(n, t):
        x = rng.normal(size=(n, t, 8))
        return x - x.mean(-1, keepdims=True)
    atlas = field(16, 200)
    atlas[:, :40] = 0
    y, p = m((field(3, 240), 40, field(8, 240), atlas, np.arange(16) % 2), None, None, None)
    assert y.shape == (3, 2, 200, 8) and p.shape == (3, 2)
    assert np.isfinite(y).all() and np.isfinite(p).all()
    print("Interface OK")
