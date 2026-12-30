#!/bin/sh
set -eu
sed -i '/^# Editable implementation below$/q' SAKE.py
cat >> SAKE.py <<'PY'
class Receiver:
    def __init__(self,scan,basis):
        ref=scan['nav'][0]
        self.p=np.zeros((len(scan['nav']),3))
        self.p[1:,0]=np.clip(np.angle((scan['nav'][1:]*ref.conj()).sum((1,2,3))),-1.5,1.5)
    def update(self,gen,*args):
        return self.p,np.ones(gen.shape)
PY
