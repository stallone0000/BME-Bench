import numpy as np
import phantom
from trainer import propose,observations
from scipy.linalg import eigh
prior = np.r_[np.tile([.4,1,.26],8),np.zeros(6)]
orig=eigh
import scipy.linalg
def logged(a,b):
    vals,v=orig(a,b)
    data.append((vals[-3:],v[:,-3:]))
    return vals,v
scipy.linalg.eigh=logged
for spec,streams in phantom.generate_suite():
    if spec['id'][:3] not in ['R06','R12','R11']:continue
    for j,pairs in enumerate(streams):
        mem={}
        for i,pr in enumerate(pairs):
            data=[]
            ev=observations(pr['X_cal'],mem)
            v=propose(ev,np.zeros((10,3)),None,mem).ravel()
            g=v@pr['a']
            L=np.std(pr['L_meas']@v)
            if abs(g-1)>.09 or L>.32 or v@prior<.50:
                print(spec['id'],j,i,'gain',g,'prior',v@prior,'norm',np.linalg.norm(v),'L',L,'count',len(ev[0]),'setups',len(mem['bank']))
                for vals,z in data:
                    print('energy',vals,'cos',abs(prior@z)/np.linalg.norm(z,axis=0),'true',abs(pr['a']@z)/np.linalg.norm(z,axis=0))
