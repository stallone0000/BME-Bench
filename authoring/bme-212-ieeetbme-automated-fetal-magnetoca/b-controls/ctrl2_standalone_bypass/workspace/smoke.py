import numpy as np
from reconstruct import reconstruct

if __name__ == "__main__":
    sensors = np.array([[x, 0., z] for z in range(-60, 61, 40)
                        for x in range(-60, 61, 40)])
    mask = np.array([[1, 1, 0], [0, 1, 1]] * 8, bool)
    rng = np.random.default_rng(0)
    args = sensors, mask, rng.normal(size=(80, 32)), rng.normal(size=(2, 250, 32))
    try:
        print([v.shape for v in reconstruct(*args)])
    except NotImplementedError:
        print("Imports OK, inverse incomplete")
