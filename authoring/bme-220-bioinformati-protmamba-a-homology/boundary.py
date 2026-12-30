import sys
sys.path[:0]=['/workspace','/tests']
import verify as v
from core.fim import pack
from core.modules import compress, calibrate
import numpy as np
v.load_frozen()
for n in (1,2,30,31,32,33,62,63,64,1024):
    rows = ['a'*n]
    cuts = [[]]
    t,p = pack(rows,cuts)
    u,w,m,b = v.reference(rows,cuts)
    assert np.array_equal(t,u) and np.array_equal(w,p)
    blob = compress(t,p,5)
    q = v.decode(blob,len(t),12)
    assert (np.abs(q-calibrate(t,p,5)[:,:,0]) < 1).all()
rows=['X','-abuzO--','cGHt','l']
cuts=[[[0,1]],[[0,1],[1,2],[2,3],[3,4],[4,5]],[[0,1],[2,4]],[]]
t,p=pack(rows,cuts)
u,w,m,b = v.reference(rows,cuts)
assert np.array_equal(t,u) and np.array_equal(w,p)
blob=compress(t,p,2**31-1)
v.decode(blob,len(t),12)
for bad in [5,1<<23,2,2 | 3<<3 | 1<<8]:
    try:
        v.decode(blob[:16]+bad.to_bytes(3,'little')+blob[19:],len(t),12)
    except ValueError: continue
    raise AssertionError(bad)
try:
    v.decode(bytes(15)+b'\x10'+bytes(19*12-16),31,12)
except ValueError: print('boundary, coordinate, and malformed archive checks passed')
else: raise AssertionError()
