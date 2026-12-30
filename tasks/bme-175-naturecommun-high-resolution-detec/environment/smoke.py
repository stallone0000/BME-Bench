import numpy as np
from pipeline import call

data = dict(obs=np.full((2, 6), 990), expected=np.full((2, 6), 1000.),
            A=np.full((2, 6), 30), B=np.full((2, 6), 32),
            group=np.zeros(2, dtype=int), sigma=np.full(2, .2),
            precision=np.full(2, 50.), error=np.full(2, .01))
if __name__ == '__main__':
    runs = call(data)
    assert runs.ndim == 2 and runs.shape[1] == 5
    print(runs)
