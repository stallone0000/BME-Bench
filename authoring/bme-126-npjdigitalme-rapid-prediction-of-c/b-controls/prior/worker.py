"""Single shared process. No generator, targets or score code imported here."""
import os
import sys
from pathlib import Path
from types import CodeType
import numpy as np

root = Path.cwd() / 'source'
sys.path.insert(0, str(root))
import predict
import integral_transform

model = predict.ModelInference
seen = set()


def fixed(owner, key, module, cls=None):
    # Check the actual bound implementation against the frozen source, including
    # cases where an override was appended in the allowed edit area.
    path = root / (module + '.py')
    prefix = path.read_bytes().split(b'# EDIT BELOW', 1)[0]
    code = compile(prefix, str(path), 'exec')
    for name in ([cls, key] if cls else [key]):
        code = next(x for x in code.co_consts if isinstance(x, CodeType) and x.co_name == name)
    original = getattr(owner, key)
    if original.__code__ != code:
        raise ValueError('replaced ' + key)

    def call(*args, **kwargs):
        seen.add(key)
        return original(*args, **kwargs)
    setattr(owner, key, call)


for method in ('__init__', 'run', 'predict', 'set_Diso', 'set_pacingsite'):
    fixed(model, method, 'predict', 'ModelInference')
fixed(predict.Sample, 'clone', 'predict', 'Sample')
edge = integral_transform.edge_features
if predict.edge_features is not edge or Path(edge.__code__.co_filename) != root / 'integral_transform.py':
    raise ValueError('edge implementation')


def measured(*args, **kwargs):
    seen.add('edge_features')
    return edge(*args, **kwargs)


predict.edge_features = measured
for i in range(int(sys.argv[1])):
    with np.load(f'in{i}.npz', allow_pickle=False) as source:
        case = dict(source)
        seen.clear()
        subject = model(case)
        result = subject.run()
        for key,n in [('skew',(6,8)), ('recovery',6), ('offset',len(case['contacts'])), ('program',len(case['leads']))]:
            result[key] = getattr(subject,key,np.zeros(n))
        if len(seen) != 7:
            raise ValueError('missing inference stage')
        if case.keys() != set(source.files):
            raise ValueError('modified keys')
        for k, v in case.items():
            ref = source[k]
            if v.dtype != ref.dtype or v.shape != ref.shape or v.tobytes() != ref.tobytes():
                raise ValueError('modified input ' + k)
        output = {}
        for k in ('focus', 'd', 'picks', 'maps', 'coeff', 'lead', 'recovery', 'offset', 'program', 'skew'):
            v = np.asarray(result[k])
            if v.dtype.kind not in 'fiu' or v.size > 150000:
                raise ValueError(k)
            output[k] = v
        np.savez('output/tmp.npz', **output)
        os.replace('output/tmp.npz', f'output/out{i}.npz')
