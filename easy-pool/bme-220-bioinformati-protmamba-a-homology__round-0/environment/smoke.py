from core.fim import pack
from core.modules import compress, LANES
import numpy as np

if __name__ == '__main__':
    t, p = pack(['A-cD', 'GH'], [[(1, 2)], []])
    assert t.shape == p.shape == (10,) and t.dtype == p.dtype == np.int64
    blob = compress(t, p, 21)
    assert isinstance(blob, bytes) and len(blob) == LANES * 19
    print('Interface OK')
