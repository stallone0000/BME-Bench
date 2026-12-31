import numpy as np
from backbone import MultimodalSurvivalLearner
import survival

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    c = rng.normal(size=(48, 3, 16))
    x = c[:10].copy()
    x[0, 2] = np.nan
    net = MultimodalSurvivalLearner()
    assert net.scores(x).shape == (10,)
    try:
        if hasattr(survival, "restore_joint"):
            y = survival.restore_joint(c, c.copy(), x.copy())
        else:
            y = np.stack(
                [
                    survival.restore(c[:, m].copy(), c[:, m].copy(), x[:, m].copy())
                    for m in range(3)
                ],
                1,
            )
        assert y.shape == x.shape and np.array_equal(np.isnan(y), np.isnan(x))
        labels = np.column_stack([np.arange(10) % 2, np.arange(1, 11) * 7.0])
        b, h = survival.CoxLoss().calibrate(net.scores(y), labels)
        assert np.ndim(b) == 0 and np.shape(h) == (3,)
        print("Interface OK")
    except NotImplementedError:
        print("Frozen model OK, calibration module unfinished")
