from pathlib import Path
import os
for p in [Path(os.environ["t"]+'/solution/encoder.inc'),*Path('a-controls').glob('*/encoder.inc')]:
 s=p.read_text()
 if 'def estimate' not in s: continue
 s=s.replace('        return estimate(self, frame)','''        # These small batched products do not benefit from BLAS worker
        # synchronization. Restore the caller's settings before returning.
        with pools.limit(limits=1, user_api="blas"):
            return estimate(self, frame)''').replace('import numpy as np\n','''import numpy as np
from threadpoolctl import ThreadpoolController

pools = ThreadpoolController()
''')
 s=s.replace('np.argsort(frame["sigma"].sum(1),kind="stable")','np.lexsort((rows,frame["sigma"].sum(1)))')
 s=s.replace('''    ll = np.logaddexp(*scores)+log_prior
    ll = ll.reshape(len(c),3,5,5,5,25).transpose(0,1,2,4,3,5).reshape(len(c),3,5,5,125)
    peak = ll.max(-1)
    msg = peak+np.log(np.exp(ll-peak[...,None]).sum(-1))''','''    shape = (len(c),3,5,5,5,25)
    parts = [(s+log_prior).reshape(shape) for s in scores]
    peak = np.maximum(*(p.max((3,5),keepdims=True) for p in parts))
    total = sum(np.exp(p-peak).sum((3,5)) for p in parts)
    msg = peak[:,:,:,0,:,0] + np.log(total)''')
 p.write_text(s)
