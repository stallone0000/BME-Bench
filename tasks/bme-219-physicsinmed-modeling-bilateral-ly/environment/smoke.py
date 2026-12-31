import numpy as np
from bilateral import Bilateral


def example():
    rng = np.random.default_rng(5)
    return dict(theta=rng.uniform(.05, .25, (3, 2, 7)),
                scans=np.array([[0,1,0,0,0,0,0,0], [-1]*8]),
                cal=np.full((3,2,8,2), .8), tau=.10,
                target=np.tile(np.repeat(np.eye(8), 3, 0), (3,1,2)),
                organ=np.full((3,3,12,16), .01),
                cord=np.full((3,4,16), .01), bath=np.ones(16), volume=.5,
                view=np.tile(np.eye(36), (8,1,1)), wash=np.ones(8),
                signal=np.full((8,36), 2.), live=np.ones((8,36)))


if __name__ == "__main__":
    c = example()
    p, m = Bilateral.assess(c)
    assert p.shape == (3,16,16) and m.shape == (3,256)
    field, w = Bilateral.plan(c,p,m)
    assert isinstance(field, (int, np.integer)) and w.shape == (16,)
    print("interface OK")
