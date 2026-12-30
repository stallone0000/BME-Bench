import numpy as np
from pipeline import decode, render

if __name__ == "__main__":
    rng = np.random.default_rng(14)
    scan = dict(ct=np.zeros((11, 8, 9)), lung=np.zeros((11, 8, 9)),
                spacing=np.ones(3), raw=np.zeros((2, 8, 3, 8, 8, 9)),
                code=rng.normal(size=(8, 3)), query=rng.normal(size=(5, 3)),
                nav=np.zeros((8, 3, 11, 8, 9)), valid=np.ones((8, 11, 8, 9)))
    scan = {k: v.astype("f") for k,v in scan.items()}
    flow, image = render(scan["ct"], decode(scan), scan["spacing"])
    print(flow.shape, image.shape)
