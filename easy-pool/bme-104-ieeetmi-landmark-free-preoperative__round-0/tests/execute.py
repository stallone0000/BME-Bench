import os,sys
from pathlib import Path
import numpy as np
root = Path(__file__).parent
sys.path.insert(0,str(root))
import engine
from models.matching import Matching
from models.deform import Deformation

calls = []
def watch(cls,method):
    original = getattr(cls,method)
    def checked(self,f,*args):
        calls.append(method)
        before = {k:v.copy() for k,v in f.items()}
        result = tuple(original(self,f,*args))
        if f.keys()!=before.keys() or any(not np.array_equal(v,f[k]) for k,v in before.items()):
            raise ValueError('frame modified')
        if any(np.iscomplexobj(v) for v in result):
            raise ValueError('complex output')
        return result
    setattr(cls,method,checked)

watch(Matching,'forward')
watch(Deformation,'register')
for i in range(36):
    calls.clear()
    with np.load(root/f'{i}.npz',allow_pickle=False) as data:
        packed = engine.estimate(dict(data))
    if not {'forward','register'}.issubset(calls) or packed.shape!=(1630,):
        raise ValueError('invalid execution')
    with os.fdopen(int(sys.argv[1]),'wb',closefd=False) as out:
        out.write(packed.tobytes())
