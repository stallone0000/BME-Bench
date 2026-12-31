import sys
sys.path[:0]=['/tests','/workspace']
import verify
from phantom import generate
import numpy as np
ref = {}
exec(open('/original.py','rb').read(),ref)
peak=0
for i in range(12):
    d,y=generate(431,i,0)
    a=verify.strain(d['md'],y,d['faces'])
    local=verify.trusted
    verify.trusted=ref
    b=verify.strain(d['md'],y,d['faces'])
    verify.trusted=local
    peak=max(peak,float(np.max(np.abs(np.array(a)-np.array(b)))))
print("maximum difference",peak)
assert peak<1e-12
