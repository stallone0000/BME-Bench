import io,socket,sys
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
channel = socket.socket(fileno=int(sys.argv[1]))
source = channel.makefile('rb')
for i in range(int(sys.argv[2])):
    size = int.from_bytes(source.read(8),'little')
    with np.load(io.BytesIO(source.read(size)),allow_pickle=False) as data:
        raw = dict(data)
    if int(raw['epoch'])==0:
        state = engine.Sequence()
    calls.clear()
    packed = engine.estimate(state.frame(raw))
    if not {'forward','register'}.issubset(calls) or packed.shape!=(1630,):
        raise ValueError('invalid execution')
    state.commit(raw,packed)
    channel.sendall(packed.tobytes())
