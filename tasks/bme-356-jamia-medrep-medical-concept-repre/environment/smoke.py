import numpy as np
from pipeline import run, validate

if __name__ == '__main__':
    rng = np.random.default_rng(6)
    pins = np.full((4, 10), -1)
    pins[:, :2] = [0, 1]
    data = dict(pins=pins)
    for k in ('ext', 'ref'):
        data[k+'_x'] = rng.normal(size=(40, 24)).astype('f')
        data[k+'_adj'] = np.zeros((40, 40), dtype='f')
        data[k+'_visits'] = rng.integers(10, size=(8, 2, 4)) + 10*np.arange(4)
    validate(run(data), pins)
    print('Interface OK')
