"""One clean schema check."""
import numpy as np
import stem
import predictor


def main():
    t = np.arange(720)/30
    raw = np.full((720,6,4,3),.45)
    raw[:,1:5, :,1] *= np.exp(-.004*np.cos(2*np.pi*1.3*t[:,None,None]))
    fields = stem.calibrate(stem.encode(raw))
    assert fields.shape == (720,4,4,2) and np.isfinite(fields).all()
    assert abs(fields[...,0]).max() <= 80
    assert fields[...,1].min() >= .001 and fields[...,1].max() <= 1
    channels = predictor.process(*stem.pool(fields))
    out = predictor.predict(channels)
    assert out.shape == (720,2) and np.isfinite(out).all()
    assert abs(out[:,0]).max() <= 6 and out[:,0].std() >= .05
    assert out[:,1].min() >= 45 and out[:,1].max() <= 150
    assert abs(np.diff(out[:,1])).max() <= 2
    print("Schema OK")


if __name__ == "__main__":
    main()
