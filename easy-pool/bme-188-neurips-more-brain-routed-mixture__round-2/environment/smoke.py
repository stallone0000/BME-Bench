import numpy as np
from brain_moe_encoder import instrument


def fixture():
    rng = np.random.default_rng(9)
    shared = dict(xy=rng.normal(size=(6, 2)), sigma=np.ones(6), group=np.arange(6) % 2,
                  noise=np.ones(6), modes=np.ones((6, 1)), rho=np.array(0.1),
                  gaze=np.zeros((1, 2)), cov=np.eye(128))
    def run():
        return dict(wash=np.full(4,.8), rest=np.array(.5), tonic=np.ones(6),
                    delayed=rng.normal(size=(2,10,4)), drain=np.roll(np.arange(6),1),
                    base=np.full(6,.1), divert=np.full(6,.4),
                    alias=np.roll(np.arange(6),3)[None,:], retain=np.full(3, .5), strength=np.ones(6),
                    segment=np.zeros(10, dtype=np.int64), leak=np.zeros((10,2)),
                    y=rng.normal(size=(10, 6)), h=rng.normal(size=(2, 10, 4)),
                    z=np.ones((10, 1)), keep=np.ones(10, dtype=bool),
                    epoch=np.zeros(4,dtype=int), options=np.array([[0]]), slot=np.arange(4), look=np.zeros(4, dtype=int))
    return (dict(shared, runs=[run()], known=rng.normal(size=(4, 128))),
            dict(shared, runs=[run()], context=rng.normal(size=(4, 4, 2, 32))))


if __name__ == '__main__':
    m = instrument()
    cal, scan = fixture()
    assert m.condition(cal['known'], scan['context']).shape == (4, 4, 32)
    try:
        result = m(cal, scan)
    except NotImplementedError as e:
        print("Frozen probe OK. Adapter incomplete:", e)
    else:
        assert result[2].shape == (1, 1) and result[2].dtype == np.int64
        for a, shape in zip(result[:2]+result[3:], [(6, 2), (1, 6, 128), (4, 128), (4, 4, 32)], strict=True):
            assert a.dtype == np.float64 and a.shape == shape and np.isfinite(a).all()
        print("Interface OK")
