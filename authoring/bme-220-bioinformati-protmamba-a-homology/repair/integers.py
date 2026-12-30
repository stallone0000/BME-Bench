import sys
sys.path[:0] = ['/workspace','/tests']
from core.fim import pack
from core import modules
from verify import decode_and_validate_archive
import numpy as np
original = modules.calibrate
for size in (31,32,33,63,64,65,129):
    ids,pos = pack(['G'*(size-1)],[[]])
    assert len(ids)==size
    for step in (1,2,7):
        cal = original(ids,pos,step)
        x = cal[:,:,0]
        x[::step] = np.rint(x[::step])
        modules.calibrate = lambda *args: cal
        blob = modules.compress(ids,pos,step)
        q,err = decode_and_validate_archive(blob,x)
        assert err is None, err
        assert np.array_equal(q[::step],x[::step])
print('21 exact-integer and mixed-input checks passed')
