"""The submission process receives only the measurement bundles."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/workspace')
from predict import ModelInference

for path in sorted(Path(sys.argv[1]).glob('*.npz')):
    with np.load(path, allow_pickle=False) as bundle:
        case = dict(bundle)
    n = len(case['xyz'])
    shapes = dict(focus=(), lead=(), d=(6,), picks=(len(case['contacts']),3),
                  coeff=(len(case['edges']),6), maps=(1+len(case['leads']),n))
    out = ModelInference(case).run()
    with path.with_suffix('.bin').open('wb') as fd:
        for key, shape in shapes.items():
            data = np.asarray(out[key])
            if data.shape != shape or data.dtype.kind not in 'iuf':
                raise ValueError(f'invalid {key}')
            data.astype('<f8').tofile(fd)
